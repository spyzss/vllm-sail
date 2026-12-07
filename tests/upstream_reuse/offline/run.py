# SPDX-License-Identifier: Apache-2.0
"""Run one shard of offline-qualified upstream files and parameter variants."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

from tests.upstream_reuse._reuse_harness import UpstreamRunner
from tests.upstream_reuse.offline.sail_partial_selection import (
    MANIFEST,
    NodeSelection,
    includes_node,
    read_nodes,
)

HERE = Path(__file__).resolve().parent
MODULE_TIMEOUT = 360


def whole_modules(pin: str) -> list[str]:
    manifest = json.loads((HERE / "whole_files.json").read_text())
    modules = manifest["modules"]
    if manifest["upstream_sha"] != pin:
        raise ValueError("The manifest must match the upstream pin")
    if modules != sorted(set(modules)):
        raise ValueError("Expected a sorted manifest of unique modules")
    for name in modules:
        path = Path(name)
        if path.parts[:1] != ("tests",) or ".." in path.parts or path.suffix != ".py":
            raise ValueError(f"Invalid upstream module: {name}")
    return modules


def assigned_modules(
    pin: str, shard: int, shards: int, requested: str = "", scope: str = "whole"
) -> dict[str, NodeSelection | None]:
    if scope not in {"whole", "partial", "all"}:
        raise ValueError(f"Unknown offline reuse scope: {scope}")
    modules: dict[str, NodeSelection | None] = {}
    if scope in {"whole", "all"}:
        modules.update(dict.fromkeys(whole_modules(pin)))
    if scope in {"partial", "all"}:
        for node, variants in read_nodes(MANIFEST, pin).items():
            path = node.partition("::")[0]
            selection = modules.setdefault(path, {})
            if selection is None:
                raise ValueError(f"Module belongs to both offline manifests: {path}")
            selection[node] = variants
    paths = sorted(modules)
    if requested:
        subset = [name.strip() for name in requested.split(",")]
        if len(subset) != len(set(subset)) or set(subset) - set(modules):
            raise ValueError(
                "Recheck paths must be distinct modules in the selected scope"
            )
        paths = sorted(subset)
    if not 1 <= shard <= shards <= len(paths):
        raise ValueError("Invalid offline shard range")
    return {path: modules[path] for path in paths[shard - 1 :: shards]}


def repository_test_view(runner: UpstreamRunner) -> Path:
    view = runner.runtime_root()
    # Preserve paths relative to the upstream tests, including Rust snapshots
    # and packaging metadata. Python must import vllm from the verified wheel.
    for item in runner.root.iterdir():
        if item.name not in {"tests", "vllm", ".git"}:
            (view / item.name).symlink_to(item, target_is_directory=item.is_dir())
    return view


def counts_from_events(path: Path, selection: NodeSelection | None = None) -> dict:
    collected = set()
    passed_phases = {}
    incomplete = set()
    issues = 0
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                # SIGKILL can interrupt the last write in this process.
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                event = row["event"]
                if event == "collected":
                    collected.update(row["nodes"])
                elif event == "collection_issue":
                    issues += 1
                elif event == "deselected":
                    issues += sum(
                        selection is None or includes_node(selection, node)
                        for node in row["nodes"]
                    )
                elif event == "fork_skip":
                    incomplete.add(row["node"])
                elif event == "phase":
                    node = row["node"]
                    if row["outcome"] == "passed" and row["xfail"] is None:
                        passed_phases.setdefault(node, set()).add(row["phase"])
                    else:
                        incomplete.add(node)
    passed = sum(
        node not in incomplete
        and passed_phases.get(node) == {"setup", "call", "teardown"}
        for node in collected
    )
    counts = {
        "collected": len(collected),
        "passed": passed,
        "collection_issues": issues,
    }
    if selection is not None:
        observed = {node.partition("[")[0] for node in collected}
        missing = set(selection) - observed
        for variants in selection.values():
            if variants is not None:
                missing.update(variants - collected)
        unexpected = {node for node in collected if not includes_node(selection, node)}
        counts.update(missing=sorted(missing), unexpected=sorted(unexpected))
        counts["collection_issues"] += len(missing) + len(unexpected)
    return counts


def terminate_tree(process):
    # Server fixtures and the upstream fork decorator create process groups.
    import psutil

    with suppress(psutil.NoSuchProcess):
        for child in reversed(psutil.Process(process.pid).children(recursive=True)):
            with suppress(psutil.NoSuchProcess):
                child.kill()
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_module(
    view: Path, module: str, output: Path, selection: NodeSelection | None = None
) -> dict:
    output.mkdir()
    events = output / "events.jsonl"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            (str(view), str(view / "tests/vllm_test_utils"), str(HERE))
        ),
        REUSE_EVENTS=str(events),
    )
    command = [
        sys.executable,
        "-m",
        "pytest",
        module,
        "-p",
        "_sail_reuse_reports",
        *(["-p", "sail_partial_selection"] if selection is not None else []),
        "-p",
        "no:cacheprovider",
        "--optional",
        "--continue-on-collection-errors",
        "--tb=short",
        "-q",
        "-rs",
    ]
    start = time.monotonic()
    timed_out = False
    with (output / "pytest.log").open("w", encoding="utf-8") as log:
        if module == "tests/plugins_tests/test_endpoint_plugins.py":
            # The upstream example is pure Python. Generate its entry-point
            # metadata in our writable test copy and expose it to this file.
            plugin = view / "tests/plugins/vllm_add_dummy_endpoint_plugin"
            setup = subprocess.run(
                [sys.executable, "setup.py", "egg_info"],
                cwd=plugin,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if setup.returncode:
                return {
                    "status": "fixture_error",
                    "exit_code": setup.returncode,
                    "seconds": round(time.monotonic() - start, 1),
                    **counts_from_events(events),
                }
            env["PYTHONPATH"] += os.pathsep + str(plugin)
        proc = subprocess.Popen(
            command,
            cwd=view,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=MODULE_TIMEOUT)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                terminate_tree(proc)
    counts = counts_from_events(events, selection)
    status = "not_passed"
    if timed_out:
        status = "timeout"
    elif (
        proc.returncode == 0
        and counts["passed"]
        and counts["passed"] == counts["collected"]
        and not counts["collection_issues"]
    ):
        status = "passed"
    return {
        "status": status,
        "exit_code": proc.returncode,
        "seconds": round(time.monotonic() - start, 1),
        **counts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("whole", "partial", "all"))
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--shards", required=True, type=int)
    parser.add_argument("--details-dir", type=Path)
    args = parser.parse_args()
    modules = assigned_modules(
        os.environ["EXPECTED_VLLM_COMMIT"],
        args.shard,
        args.shards,
        os.environ.get("REUSE_CANDIDATE_FILES", ""),
        args.scope,
    )
    reports = Path(os.environ["REUSE_RESULTS_DIR"])
    output = args.details_dir or reports / "offline"
    output.mkdir()
    plan = {
        "shard": args.shard,
        "shards": args.shards,
        "scope": args.scope,
        "modules": list(modules),
        "timeout_seconds": MODULE_TIMEOUT,
        "upstream_sha": os.environ["EXPECTED_VLLM_COMMIT"],
        "sail_sha": os.environ["TESTED_SAIL_COMMIT"],
        "wheel_sha": os.environ["EXPECTED_SAIL_COMMIT"],
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    runner = UpstreamRunner(Path(os.environ["VLLM_SOURCE_ROOT"]), strict=True)
    results = []
    try:
        view = repository_test_view(runner)
        with (output / "results.jsonl").open("w", encoding="utf-8") as summary:
            for index, (module, selection) in enumerate(modules.items()):
                details = output / str(index)
                result = run_module(view, module, details, selection)
                row = {"module": module, "artifact": index, **result}
                results.append(row)
                summary.write(json.dumps(row) + "\n")
                summary.flush()
                print(f"{module} {result}", flush=True)
                if args.details_dir and result["status"] != "passed":
                    with (details / "pytest.log").open("rb") as log:
                        size = log.seek(0, os.SEEK_END)
                        log.seek(max(0, size - 8192))
                        print(log.read().decode(errors="replace"), flush=True)
    finally:
        runner.close()
    (reports / "extended-report.json").write_text(
        json.dumps({**plan, "results": results}, indent=2) + "\n"
    )
    return int(any(result["status"] != "passed" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())

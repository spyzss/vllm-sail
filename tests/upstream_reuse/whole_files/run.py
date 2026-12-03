# SPDX-License-Identifier: Apache-2.0
"""Run one disjoint shard of whole upstream modules in a disconnected container."""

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

HERE = Path(__file__).resolve().parent
MODULE_TIMEOUT = 360


def assigned_modules(
    pin: str, shard: int, shards: int, requested: str = ""
) -> list[str]:
    manifest = json.loads((HERE / "manifest.json").read_text())
    modules = manifest["modules"]
    if manifest["upstream_sha"] != pin:
        raise ValueError("The manifest must match the upstream pin")
    if modules != sorted(set(modules)):
        raise ValueError("Expected a sorted manifest of unique modules")
    for name in modules:
        path = Path(name)
        if path.parts[:1] != ("tests",) or ".." in path.parts or path.suffix != ".py":
            raise ValueError(f"Invalid upstream module: {name}")
    if requested:
        subset = [name.strip() for name in requested.split(",")]
        if len(subset) != len(set(subset)) or set(subset) - set(modules):
            raise ValueError(
                "Recheck paths must be distinct whole files in the pinned manifest"
            )
        modules = sorted(subset)
    if not 1 <= shard <= shards <= len(modules):
        raise ValueError("Invalid whole-file shard range")
    return modules[shard - 1 :: shards]


def repository_test_view(runner: UpstreamRunner) -> Path:
    view = runner.runtime_root()
    # Preserve paths relative to the upstream tests, including Rust snapshots
    # and packaging metadata. Python must import vllm from the verified wheel.
    for item in runner.root.iterdir():
        if item.name not in {"tests", "vllm", ".git"}:
            (view / item.name).symlink_to(item, target_is_directory=item.is_dir())
    return view


def counts_from_events(path: Path) -> dict:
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
                    issues += len(row["nodes"])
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
    return {"collected": len(collected), "passed": passed, "collection_issues": issues}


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


def run_module(view: Path, module: str, output: Path) -> dict:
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
        "_sail_whole_file_reports",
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
    counts = counts_from_events(events)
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
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--shards", required=True, type=int)
    args = parser.parse_args()
    modules = assigned_modules(
        os.environ["EXPECTED_VLLM_COMMIT"],
        args.shard,
        args.shards,
        os.environ.get("REUSE_CANDIDATE_FILES", ""),
    )
    output = Path(os.environ["REUSE_RESULTS_DIR"]) / "whole-files"
    output.mkdir()
    (output / "plan.json").write_text(
        json.dumps(
            {
                "shard": args.shard,
                "shards": args.shards,
                "modules": modules,
                "timeout_seconds": MODULE_TIMEOUT,
                "upstream_sha": os.environ["EXPECTED_VLLM_COMMIT"],
                "sail_sha": os.environ["TESTED_SAIL_COMMIT"],
                "wheel_sha": os.environ["EXPECTED_SAIL_COMMIT"],
            },
            indent=2,
        )
        + "\n"
    )
    runner = UpstreamRunner(Path(os.environ["VLLM_SOURCE_ROOT"]), strict=True)
    failures = 0
    try:
        view = repository_test_view(runner)
        with (output / "results.jsonl").open("w", encoding="utf-8") as summary:
            for index, module in enumerate(modules):
                result = run_module(view, module, output / str(index))
                summary.write(
                    json.dumps({"module": module, "artifact": index, **result}) + "\n"
                )
                summary.flush()
                print(f"{module} {result}", flush=True)
                failures += result["status"] != "passed"
    finally:
        runner.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

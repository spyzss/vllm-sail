# SPDX-License-Identifier: Apache-2.0
"""Run the selected definitions of mixed modules in a disconnected container."""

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
PARTIAL = HERE.parent / "partial_files"
SELECTION_REVISION = "fcec7092a7714089d6e9b7ae1d9d5620ed26330f"


def assigned_modules(
    pin: str, shard: int, shards: int, manifest_dir: Path = HERE
) -> list[str]:
    manifest = json.loads((manifest_dir / "manifest.json").read_text())
    modules = list(manifest["modules"])
    if manifest["upstream_sha"] != pin or not 1 <= shard <= shards <= len(modules):
        raise ValueError("The manifest must match the upstream pin and shard range")
    if modules != sorted(set(modules)):
        raise ValueError("Expected a sorted manifest of unique modules")
    for name in modules:
        path = Path(name)
        if path.parts[:1] != ("tests",) or ".." in path.parts or path.suffix != ".py":
            raise ValueError(f"Invalid upstream module: {name}")
    return modules[shard - 1 :: shards]


def counts_from_events(path: Path, definitions: set[str] | None = None) -> dict:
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
                        definitions is None or n.partition("[")[0] in definitions
                        for n in row["nodes"]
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
    observed_definitions = {n.partition("[")[0] for n in collected}
    if definitions is not None and observed_definitions - definitions:
        raise RuntimeError(
            f"Out-of-scope test collected: {observed_definitions - definitions}"
        )
    return {
        "collected": len(collected),
        "passed": passed,
        "collection_issues": issues,
        "unmatched": sorted((definitions or set()) - observed_definitions),
    }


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
    view: Path,
    module: str,
    output: Path,
    names: list[str] | None = None,
    exact_node: str | None = None,
) -> dict:
    output.mkdir()
    events = output / "events.jsonl"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(view), str(HERE), str(PARTIAL))),
        REUSE_EVENTS=str(events),
    )
    if exact_node is not None:
        env["PYTHONUNBUFFERED"] = "1"
    command = [
        sys.executable,
        "-m",
        "pytest",
        exact_node or module,
        "-p",
        "_sail_whole_file_reports",
        *(["-p", "sail_partial_selection"] if names is not None else []),
        "-p",
        "no:cacheprovider",
        "--optional",
        "--continue-on-collection-errors",
        "--tb=short",
        "-q",
        "-rs",
        *(
            ["--capture=tee-sys", "-o", f"faulthandler_timeout={MODULE_TIMEOUT - 30}"]
            if exact_node is not None
            else []
        ),
    ]
    start = time.monotonic()
    timed_out = False
    with (output / "pytest.log").open("w", encoding="utf-8") as log:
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
    counts = counts_from_events(
        events, None if names is None else {f"{module}::{name}" for name in names}
    )
    if exact_node is not None and events.is_file():
        with events.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                event = json.loads(line)
                if event["event"] == "collected" and set(event["nodes"]) - {exact_node}:
                    raise ValueError(
                        f"Collection exceeded the requested node {exact_node}"
                    )
                if (
                    event["event"] in {"started", "phase"}
                    and event["node"] != exact_node
                ):
                    raise ValueError(f"Unexpected execution outside {exact_node}")
    status = "not_passed"
    if timed_out:
        status = "timeout"
    elif (
        proc.returncode == 0
        and counts["passed"]
        and counts["passed"] == counts["collected"]
        and not counts["collection_issues"]
        and not counts["unmatched"]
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
    partial = json.loads((PARTIAL / "manifest.json").read_text())
    pending = json.loads((HERE.parent / "partial_pending.json").read_text())
    pin = os.environ["EXPECTED_VLLM_COMMIT"]
    if partial["upstream_sha"] != pin or pending["upstream_sha"] != pin:
        raise ValueError("Recovery requires the same pinned vLLM as the original run")
    if pending["candidate_commit"] != SELECTION_REVISION:
        raise ValueError("Candidate revision mismatch")
    nodes = pending["nodes"]
    allowed = {
        f"{module}::{name}"
        for module, names in partial["modules"].items()
        for name in names
    }
    if (
        not nodes
        or nodes != sorted(set(nodes))
        or any(n.partition("[")[0] not in allowed for n in nodes)
        or not 1 <= args.shard <= args.shards <= len(nodes)
    ):
        raise ValueError("Invalid list of previously uncompleted parameter nodes")
    selected = nodes[args.shard - 1 :: args.shards]
    output = Path(os.environ["REUSE_RESULTS_DIR"]) / "partial-retry"
    output.mkdir()
    (output / "plan.json").write_text(
        json.dumps(
            {
                "shard": args.shard,
                "shards": args.shards,
                "nodes": selected,
                "first_run": pending["first_run"],
                "candidate_commit": SELECTION_REVISION,
                "timeout_per_node_seconds": MODULE_TIMEOUT,
                "upstream_sha": pin,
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
        view = runner.runtime_root()
        # The tests import the installed wheel but use templates, benchmark
        # helpers and other repository fixtures from the exact upstream checkout.
        for name in (
            "examples",
            "benchmarks",
            "tools",
            "recipes",
            "docs",
            ".buildkite",
            "pyproject.toml",
        ):
            (view / name).symlink_to(runner.root / name)
        with (output / "results.jsonl").open("w", encoding="utf-8") as summary:
            for index, node in enumerate(selected):
                module, _, name = node.partition("[")[0].partition("::")
                result = run_module(view, module, output / str(index), [name], node)
                summary.write(
                    json.dumps(
                        {"node": node, "module": module, "artifact": index, **result}
                    )
                    + "\n"
                )
                summary.flush()
                print(f"{node} {result}", flush=True)
                failures += result["status"] != "passed"
    finally:
        runner.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

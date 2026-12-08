# SPDX-License-Identifier: Apache-2.0
"""Run whole upstream test files from module lists in a tests-only checkout."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import suppress
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

MODULE = re.compile(r"[a-z][a-z0-9_]*")
FILE_TIMEOUT = 600


def load_modules(directory: Path, requested: str) -> dict[str, list[str]]:
    if directory.resolve() != directory.absolute() or not directory.is_dir():
        raise ValueError(f"Expected a regular module directory: {directory}")
    modules = {}
    for file in sorted(directory.glob("*.json")):
        name = file.stem
        if requested and name != requested:
            continue
        if not MODULE.fullmatch(name) or file.is_symlink() or not file.is_file():
            raise ValueError(f"Invalid module list: {file}")
        try:
            paths = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid module JSON in {file}: {error}") from error
        if (
            not isinstance(paths, list)
            or not paths
            or not all(isinstance(path, str) for path in paths)
        ):
            raise ValueError(f"Expected a non-empty JSON array of test paths in {file}")
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate test paths in {file}")
        for name_in_list in paths:
            path = PurePosixPath(name_in_list)
            if (
                not path.is_relative_to("tests")
                or path.as_posix() != name_in_list
                or ".." in path.parts
                or not (path.match("test_*.py") or path.match("*_test.py"))
                or ":" in name_in_list
                or not name_in_list.isprintable()
            ):
                raise ValueError(
                    f"Expected an upstream pytest file in {file}: {name_in_list}"
                )
        modules[name] = paths
    if not modules:
        raise ValueError(
            f"No upstream reuse lists found for {requested or 'all modules'}"
        )
    return modules


def run_pytest(counts_path: Path, arguments: list[str]) -> int:
    import pytest

    passed: Counter[str] = Counter()

    class RecordPasses:
        def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
            if (
                report.when == "call"
                and report.passed
                and not hasattr(report, "wasxfail")
            ):
                passed[report.nodeid.partition("::")[0]] += 1

        def pytest_sessionfinish(self) -> None:
            counts_path.write_text(json.dumps(passed), encoding="utf-8")

    sys.path.insert(0, str(Path.cwd()))
    return pytest.main(arguments, plugins=[RecordPasses()])


def kill_test_process(process: subprocess.Popen) -> None:
    # Server fixtures can start independent process groups inside this pytest run.
    with suppress(ImportError):
        import psutil

        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    child.kill()
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_files(
    paths: list[str], temp: Path, reports: ElementTree.Element, isolate: bool
) -> dict[str, dict]:
    junit = temp / "pytest.xml"
    passed_json = temp / "passed.json"
    junit.unlink(missing_ok=True)
    passed_json.unlink(missing_ok=True)
    args = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "_pytest",
        str(passed_json),
        *paths,
        "-q",
        "-ra",
        "--tb=short",
        "-p",
        "no:cacheprovider",
        "--continue-on-collection-errors",
        "-o",
        "junit_family=xunit1",
        f"--junitxml={junit}",
    ]
    print(f"Running whole upstream files: {', '.join(paths)}")
    started = time.monotonic()
    process = subprocess.Popen(args, start_new_session=True)
    try:
        exit_code = process.wait(timeout=FILE_TIMEOUT if isolate else None)
    except subprocess.TimeoutExpired:
        exit_code = None
        print(f"Timed out after {FILE_TIMEOUT}s: {paths[0]}")
    finally:
        if process.poll() is None:
            kill_test_process(process)
    elapsed = round(time.monotonic() - started, 1)
    passed = (
        json.loads(passed_json.read_text(encoding="utf-8"))
        if passed_json.exists()
        else {}
    )
    cases = {path: Counter() for path in paths}
    durations: Counter[str] = Counter()
    if junit.exists():
        for suite in ElementTree.parse(junit).getroot():
            reports.append(suite)
            for case in suite.iter("testcase"):
                path = paths[0] if isolate else case.get("file", case.get("name"))
                if path in cases:
                    cases[path]["collected"] += 1
                    durations[path] += float(case.get("time", "0"))
                    for field in ("failure", "error", "skipped"):
                        if case.find(field) is not None:
                            cases[path][field] += 1

    results = {}
    for path, counts in cases.items():
        if exit_code is None:
            status = "timeout"
        elif exit_code < 0:
            status = "crash"
        elif counts["error"]:
            status = "error"
        elif counts["failure"]:
            status = "failed"
        elif isolate and exit_code not in (0, 5):
            status = "error"
        elif passed.get(path, 0):
            status = "passed"
        elif counts["skipped"]:
            status = "skipped"
        elif not counts["collected"] and exit_code not in (0, 5):
            status = "error"
        else:
            status = "empty"
        results[path] = {
            "status": status,
            "exit_code": exit_code,
            "seconds": elapsed if isolate else round(durations[path], 1),
            "passed": passed.get(path, 0),
            **counts,
        }
        print(f"{path}: {status} ({results[path]['passed']} passed)")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modules-dir", type=Path, required=True)
    parser.add_argument("--module", default="")
    parser.add_argument(
        "--batch-module",
        action="store_true",
        help="Run a selected module in one pytest process",
    )
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        modules = load_modules(args.modules_dir, args.module)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    files = list(dict.fromkeys(path for paths in modules.values() for path in paths))
    results = {
        file: {"status": "pending" if Path(file).is_file() else "missing", "passed": 0}
        for file in files
    }
    reports = ElementTree.Element("testsuites")
    args.results_dir.mkdir(parents=True, exist_ok=True)

    def save_results() -> None:
        (args.results_dir / "report.json").write_text(
            json.dumps({"modules": modules, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
        ElementTree.ElementTree(reports).write(
            args.results_dir / "pytest.xml", encoding="utf-8"
        )

    save_results()
    failed = False
    isolate = bool(args.module) and not args.batch_module
    with tempfile.TemporaryDirectory(prefix="reuse-pytest-") as temp:
        for module, paths in modules.items():
            print(f"=== Upstream reuse module {module} ({len(paths)} files) ===")
            runnable = [path for path in paths if results[path]["status"] == "pending"]
            batches = [[path] for path in runnable] if isolate else [runnable]
            for batch in filter(None, batches):
                batch_results = run_files(batch, Path(temp), reports, isolate=isolate)
                failed |= any(
                    result["exit_code"] not in (0, 5)
                    for result in batch_results.values()
                )
                results.update(batch_results)
                save_results()
            counts = Counter(results[path]["status"] for path in paths)
            summary = ", ".join(
                f"{count} {status}" for status, count in sorted(counts.items())
            )
            print(f"Upstream reuse module {module}: {summary}")
            if not any(results[path]["passed"] for path in paths):
                print(f"Upstream reuse module {module} did not pass any tests")
                failed = True
    if failed or any(
        result["status"] not in {"passed", "skipped"} for result in results.values()
    ):
        print(
            "Upstream reuse has failed, missing or unverified files. See report.json."
        )
        return 1
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["_pytest"]:
        raise SystemExit(run_pytest(Path(sys.argv[2]), sys.argv[3:]))
    raise SystemExit(main())

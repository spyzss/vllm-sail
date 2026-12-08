# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import types
from collections import Counter
from contextlib import suppress
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
MODULE = Path(__file__).resolve()
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _write(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _parameter(value: Any, depth: int = 0) -> Any:
    if value is None or isinstance(value, str | bool | int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if depth < 4 and isinstance(value, list | tuple) and len(value) <= 32:
        return [_parameter(item, depth + 1) for item in value]
    if depth < 4 and isinstance(value, dict) and len(value) <= 32:
        if all(isinstance(key, str) for key in value):
            return {key: _parameter(item, depth + 1) for key, item in value.items()}
    if isinstance(value, types.FunctionType | type):
        return {"symbol": f"{value.__module__}.{value.__qualname__}"}
    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    if kind in {"torch.dtype", "torch.device"}:
        return {"symbol": str(value)}
    return {"opaque_type": kind}


class Observer:
    def __init__(self, path: Path, phase: str, expected: list[str] | None = None):
        self.path = path
        self.phase = phase
        self.expected = expected
        self.events = self.path.with_suffix(".events.log")
        self.events.write_text("", encoding="utf-8")
        self.data = {
            "schema": 1,
            "phase": phase,
            "python_version": sys.version.split()[0],
            "pytest_version": getattr(
                sys.modules.get("pytest"), "__version__", "not_loaded"
            ),
            "complete": False,
            "nodeids": [],
            "items": [],
            "errors": [],
            "outcomes": {},
            "skip_details": {},
            "dynamic_fixture_trace": "not_collected",
        }
        _write(self.path, self.data)

    def pytest_collectreport(self, report) -> None:
        if report.failed:
            self.data["errors"].append(str(report.longrepr)[-4000:])

    def pytest_collection_finish(self, session) -> None:
        self.data["nodeids"] = [item.nodeid for item in session.items]
        root = Path.cwd().resolve()
        for item in session.items:
            fixture_info = getattr(item, "_fixtureinfo", None)
            fixtures = {}
            for name, definitions in getattr(
                fixture_info, "name2fixturedefs", {}
            ).items():
                if not definitions:
                    continue
                definition = definitions[-1]
                function = definition.func
                symbol = (
                    f"{function.__module__}.{function.__qualname__}"
                    if isinstance(function, types.FunctionType)
                    else f"{type(function).__module__}.{type(function).__qualname__}"
                )
                row = {
                    "scope": definition.scope,
                    "arguments": list(definition.argnames),
                    "symbol": symbol,
                }
                filename = (
                    inspect.getsourcefile(function)
                    if isinstance(function, types.FunctionType)
                    else None
                )
                if filename:
                    source = Path(filename).resolve()
                    if source.is_relative_to(root) and source.is_file():
                        row["source"] = source.relative_to(root).as_posix()
                fixtures[name] = row
            callspec = getattr(item, "callspec", None)
            self.data["items"].append(
                {
                    "nodeid": item.nodeid,
                    "markers": [mark.name for mark in item.iter_markers()],
                    "parameters": {
                        name: _parameter(value)
                        for name, value in getattr(callspec, "params", {}).items()
                    },
                    "fixture_names": list(getattr(item, "fixturenames", [])),
                    "fixture_definitions": fixtures,
                }
            )
        if self.expected is not None and self.data["nodeids"] != self.expected:
            import pytest

            self.data["errors"].append(
                "collection differs from the frozen execution plan"
            )
            _write(self.path, self.data)
            raise pytest.UsageError("collection differs from the frozen execution plan")
        _write(self.path, self.data)

    def pytest_runtest_logreport(self, report) -> None:
        outcomes = self.data["outcomes"]
        previous = outcomes.get(report.nodeid)
        if report.failed:
            outcomes[report.nodeid] = "failed" if report.when == "call" else "error"
        elif report.skipped and previous not in {"failed", "error"}:
            outcomes[report.nodeid] = "skipped"
            reason = (
                report.longrepr[-1]
                if isinstance(report.longrepr, tuple)
                else str(report.longrepr)
            )
            self.data["skip_details"][report.nodeid] = {
                "reason": str(reason),
                "type": "pytest.xfail"
                if hasattr(report, "wasxfail")
                else "pytest.skip",
            }
        elif report.when == "call" and report.passed:
            if previous not in {"failed", "error", "skipped"}:
                outcomes[report.nodeid] = "passed"
        event = {
            "nodeid": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "final_outcome": outcomes.get(report.nodeid),
            "skip_detail": self.data["skip_details"].get(report.nodeid),
        }
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        self.data["complete"] = True
        self.data["returncode"] = int(exitstatus)
        _write(self.path, self.data)


def _arguments(entry, junit: Path | None = None, collect: bool = False) -> list[str]:
    args = [*(entry.nodeids or (entry.path,)), "-q", "-ra", "--tb=short"]
    args += ["-p", "no:cacheprovider", "--continue-on-collection-errors"]
    if entry.markers:
        args += ["-m", entry.markers]
    if entry.keywords:
        args += ["-k", entry.keywords]
    for node in entry.deselect:
        args += ["--deselect", node]
    if collect:
        args.append("--collect-only")
    if junit is not None:
        args += ["-o", "junit_family=xunit1", f"--junitxml={junit}"]
    return args


def _bootstrap(runtime: str, observation: Path, phase: str, expected: Path | None):
    return runtime + (
        "import importlib.util\nimport json\nfrom pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('reuse_observer', {str(MODULE)!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        f"expected_path = {(str(expected) if expected is not None else None)!r}\n"
        "expected = json.loads(Path(expected_path).read_text()) if expected_path is not None else None\n"
        f"observer = module.Observer(Path({str(observation)!r}), {phase!r}, expected)\n"
        "try:\n"
        "    code = pytest.main(sys.argv[1:], plugins=[observer])\n"
        "finally:\n"
        "    module._write(observer.path, observer.data)\n"
        "raise SystemExit(code)\n"
    )


def _stop(process: subprocess.Popen) -> None:
    with suppress(ImportError):
        import psutil

        with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            for child in reversed(psutil.Process(process.pid).children(recursive=True)):
                with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                    child.kill()
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _invoke(
    runner, harness, core, entry, directory: Path, phase: str, expected=None
) -> dict:
    observation = directory / f"{entry.id}.{phase}.json"
    junit = directory / f"{entry.id}.xml" if phase == "run" else None
    log = directory / f"{entry.id}.{phase}.log"
    env = runner.build_env(entry)
    env.pop("GH_TOKEN", None)
    env.pop("GITHUB_TOKEN", None)
    with tempfile.TemporaryDirectory(prefix="reuse-config-") as temporary:
        if entry.config_fixtures:
            mapping = {}
            for repo in entry.config_fixtures:
                config = harness.HERE / "config_fixtures" / repo
                if not (config / "config.json").is_file():
                    raise ValueError(f"missing bundled model configuration: {repo}")
                mapping[repo] = str(config)
            redirect = Path(temporary) / "redirect.json"
            _write(redirect, mapping)
            env["VLLM_MODEL_REDIRECT_PATH"] = str(redirect)
        expected_path = None
        if expected is not None:
            expected_path = directory / f"{entry.id}.expected.json"
            _write(expected_path, expected)
        code = _bootstrap(harness.RUNTIME_SETUP, observation, phase, expected_path)
        command = [
            sys.executable,
            "-c",
            code,
            *_arguments(entry, junit, phase == "collect"),
        ]
        with log.open("w", encoding="utf-8") as stream:
            process = subprocess.Popen(
                command,
                cwd=runner.runtime_root(),
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            timed_out = False
            try:
                returncode = process.wait(timeout=harness.RUN_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                timed_out = True
                _stop(process)
                returncode = -1
            finally:
                _stop(process)
    try:
        data = core._load(str(observation))
        if not isinstance(data, dict):
            raise ValueError("observation must be an object")
    except (ValueError, OSError, UnicodeError) as error:
        data = {"complete": False, "errors": [f"invalid pytest observation: {error}"]}
    if not data.get("complete"):
        events = observation.with_suffix(".events.log")
        outcomes = {}
        skip_details = {}
        try:
            for line in core.read_bytes(str(events)).decode("utf-8").splitlines():
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("event journal records must be objects")
                if event.get("final_outcome") is not None:
                    outcomes[event["nodeid"]] = event["final_outcome"]
                    if event["final_outcome"] == "skipped" and event.get("skip_detail"):
                        skip_details[event["nodeid"]] = event["skip_detail"]
        except (ValueError, KeyError, OSError, UnicodeError) as error:
            data.setdefault("errors", []).append(f"incomplete event journal: {error}")
        data["outcomes"] = outcomes
        data["skip_details"] = skip_details
    data.update(returncode=returncode, timed_out=timed_out)
    data.setdefault("complete", False)
    data.setdefault("nodeids", [])
    data.setdefault("errors", [])
    data.setdefault("outcomes", {})
    if not data.get("complete"):
        data["errors"].append("pytest did not produce a complete observation")
    _write(observation, data)
    with log.open(encoding="utf-8", errors="replace") as stream:
        while chunk := stream.read(65536):
            print(chunk, end="", flush=True)
    return data


def _sha(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def _scope(root: Path, value: str) -> str:
    if not value or value != value.strip() or "\\" in value or ":" in value:
        raise ValueError(f"invalid test scope: {value!r}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(f"invalid test scope: {value!r}")
    if not path.is_relative_to("tests"):
        raise ValueError(f"scope must be beneath tests: {value!r}")
    resolved = root / path
    if resolved.resolve() != resolved.absolute() or not resolved.is_dir():
        raise ValueError(f"scope is not a regular test directory: {value!r}")
    return value


def _entries(harness, snapshot: dict, target: str, scopes: list[str], baseline) -> list:
    if baseline is None:
        entries = harness.load_manifest()
    else:
        rows = baseline["plan"]["entries"]
        entries = []
        for row in rows:
            values = {
                field: row[field]
                for field in harness.ReuseEntry._fields
                if field in row
            }
            required = set(harness.ReuseEntry._fields) - set(
                harness.ReuseEntry._field_defaults
            )
            if not required <= values.keys():
                raise ValueError("baseline entry lacks reviewed execution metadata")
            for field in ("chips", "deselect", "xfail", "config_fixtures", "nodeids"):
                if field in values:
                    values[field] = tuple(values[field])
            if values.get("hub_repos") is not None:
                values["hub_repos"] = tuple(values["hub_repos"])
            if "allowed_skips" in values:
                values["allowed_skips"] = tuple(values["allowed_skips"])
            entries.append(harness.ReuseEntry(**values))
    known = {entry.path for entry in entries}
    for index, path in enumerate(sorted(snapshot["files"])):
        if path in known or not any(
            Path(path).is_relative_to(scope) for scope in scopes
        ):
            continue
        entries.append(
            harness.ReuseEntry(
                id=f"candidate-{index}",
                path=path,
                mode="direct",
                chips=(target,),
                category="candidate",
                reason="discovered in an explicitly requested candidate suite",
                min_tests=1,
                markers="",
                keywords="",
                deselect=(),
                env={},
                xfail=(),
                skip_reason="",
            )
        )
    for entry in entries:
        if not IDENTIFIER.fullmatch(entry.id):
            raise ValueError(f"invalid entry identifier: {entry.id!r}")
    return [
        entry for entry in entries if target in entry.chips and not entry.skip_reason
    ]


def _result(harness, entry, observed: dict, junit: Path) -> dict:
    try:
        collected, failures, errors, skipped, failed, skipped_cases, passed_names = (
            harness._parse_junit(junit)
        )
    except (ValueError, OSError, ElementTree.ParseError) as error:
        return {
            "status": "unclassified",
            "verified": False,
            "stage": "artifact",
            "classification": "unclassified",
            "reason": f"invalid JUnit evidence: {error}",
            "returncode": observed["returncode"],
            "nodeids": observed.get("nodeids", []),
            "outcomes": observed.get("outcomes", {}),
        }
    passed = max(collected - failures - errors - skipped, 0)
    result = harness.RunResult(
        returncode=observed["returncode"],
        collected=collected,
        passed=passed,
        failures=failures,
        errors=errors,
        skipped=skipped,
        failed_names=tuple(failed),
        tail="; ".join(observed.get("errors", [])),
        skipped_cases=tuple(skipped_cases),
        passed_names=tuple(passed_names),
    )
    problem = harness.strict_result_error(entry, result)
    outcomes = observed.get("outcomes", {})
    observed_nodes = observed.get("nodeids", [])
    complete = bool(observed.get("complete")) and set(outcomes) == set(observed_nodes)
    counts = Counter(outcomes.values())
    consistent = (
        counts["passed"] == passed
        and counts["failed"] == failures
        and counts["error"] == errors
        and counts["skipped"] == skipped
    )
    verified = (
        problem is None and complete and consistent and collected == len(observed_nodes)
    )
    if verified:
        classification = "reviewed_failure" if failures else "passed"
        status = "passed"
    elif failures:
        classification, status = "candidate_failure", "failed"
    elif collected and skipped == collected:
        classification, status = "coverage_changed", "coverage_changed"
    else:
        classification, status = "unclassified", "unclassified"
    return {
        "status": status,
        "verified": verified,
        "classification": classification,
        "stage": "execution",
        "observation": "timeout"
        if observed.get("timed_out")
        else "crash"
        if observed["returncode"] < 0
        else status,
        "returncode": result.returncode,
        "collected": collected,
        "passed": passed,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "nodeids": observed_nodes,
        "outcomes": outcomes,
        "skip_details": observed.get("skip_details", {}),
        "reason": problem
        or ("incomplete per-node execution evidence" if not verified else ""),
    }


def run(args) -> int:
    core = _load(MODULE.with_name("ppu_upstream_reuse_plan.py"), "reuse_plan_core")
    harness = _load(
        ROOT / "tests/upstream_reuse/_reuse_harness.py", "reuse_existing_harness"
    )
    root = args.root.resolve()
    if _sha(root) != args.upstream_sha:
        raise ValueError("test checkout does not match the requested upstream SHA")
    if _sha(ROOT) != args.tested_sail_sha:
        raise ValueError("tested SAIL checkout does not match the requested SHA")
    scopes = [_scope(root, value) for value in args.scope]
    if args.mode == "regression" and scopes:
        raise ValueError("regression mode cannot add unqualified candidate scopes")
    if args.mode == "candidate" and not scopes:
        raise ValueError("candidate mode requires at least one explicit test scope")
    directory = args.results_dir
    if directory.is_symlink():
        raise ValueError("results directory must not be a symlink")
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("inventory.json", "plan.json", "report.json", "coverage.json"):
        if (directory / name).exists():
            raise ValueError(f"refusing to overwrite prior run artifact: {name}")
    snapshot = core.inventory(root)
    _write(directory / "inventory.json", snapshot)
    baseline = core._load(str(args.baseline)) if args.baseline else None
    if baseline is not None:
        core.validate_baseline(baseline)
        if baseline["plan"]["identity"]["target"] != args.target:
            raise ValueError("baseline execution target does not match this run")
        if (
            args.mode == "regression"
            and baseline["plan"]["identity"]["upstream_sha"] != args.upstream_sha
        ):
            raise ValueError("a new upstream revision requires candidate qualification")
    entries = _entries(
        harness,
        snapshot,
        args.target,
        scopes,
        baseline if args.mode == "regression" else None,
    )
    for scope in scopes:
        if not any(Path(entry.path).is_relative_to(scope) for entry in entries):
            raise ValueError(
                f"candidate scope contains no runnable discovered tests: {scope}"
            )
    identity = {
        "upstream_sha": args.upstream_sha,
        "sail_sha": args.sail_sha,
        "tested_sail_sha": args.tested_sail_sha,
        "target": args.target,
        "mode": args.mode,
    }
    runtime = directory / "runtime-identity.json"
    if args.target != "cpu" and not runtime.is_file():
        raise ValueError(
            "PPU execution requires the wheel launcher's validated runtime identity"
        )
    if runtime.is_file():
        environment = json.loads(runtime.read_text())
        if (
            environment.get("upstream_sha") != args.upstream_sha
            or environment.get("wheel_source_sha") != args.sail_sha
        ):
            raise ValueError(
                "runtime identity does not match the requested wheel versions"
            )
        if environment.get("tested_sha") != args.tested_sail_sha:
            raise ValueError("runtime identity does not match the tested SAIL source")
        if args.target != "cpu" and (
            environment.get("is_ppu") is not True
            or environment.get("cuda_available") is not True
        ):
            raise ValueError("runtime identity does not describe a real PPU execution")
        if args.target == "890p" and environment.get("device_count") != 1:
            raise ValueError("M890 qualification requires one visible device")
        identity["environment"] = environment
    core.make_plan(identity, [entry._asdict() for entry in entries], snapshot, {})
    collections = {}
    results = {}
    runner = harness.UpstreamRunner(root, strict=True, execution_target=args.target)
    try:
        view = runner.runtime_root()
        for name in (
            "pyproject.toml",
            "pytest.ini",
            ".pytest.ini",
            "setup.cfg",
            "tox.ini",
            "conftest.py",
        ):
            source = root / name
            if source.is_symlink():
                raise ValueError(
                    f"upstream pytest configuration must not be a symlink: {name}"
                )
            if source.is_file():
                (view / name).write_bytes(source.read_bytes())
        for entry in entries:
            print(
                f"Collecting upstream reuse entry: {entry.id} ({entry.path})",
                flush=True,
            )
            if entry.path not in snapshot["files"]:
                collections[entry.id] = {"returncode": 0, "nodeids": [], "errors": []}
                results[entry.id] = {
                    "status": "coverage_changed",
                    "verified": False,
                    "stage": "discovery",
                    "classification": "coverage_changed",
                    "reason": "reviewed test file is absent from the current revision",
                }
                continue
            if entry.hub_repos:
                reachable, probe = harness.hub_reachable()
                gap = harness.offline_hub_gap(entry, probe) if not reachable else None
                if gap:
                    collections[entry.id] = {
                        "returncode": 2,
                        "nodeids": [],
                        "errors": [gap],
                    }
                    results[entry.id] = {
                        "status": "unclassified",
                        "verified": False,
                        "stage": "environment",
                        "classification": "unclassified",
                        "reason": gap,
                    }
                    continue
            observed = _invoke(runner, harness, core, entry, directory, "collect")
            collections[entry.id] = {
                "returncode": observed["returncode"],
                "nodeids": observed["nodeids"],
                "errors": observed["errors"],
                "parameters": {
                    item["nodeid"]: item["parameters"]
                    for item in observed.get("items", [])
                },
            }
            if observed["returncode"] or not observed["complete"] or observed["errors"]:
                results[entry.id] = {
                    "status": "unclassified",
                    "verified": False,
                    "stage": "collection",
                    "classification": "unclassified",
                    "reason": "; ".join(observed["errors"]),
                    "returncode": observed["returncode"],
                    "nodeids": observed["nodeids"],
                }
            elif not observed["nodeids"]:
                results[entry.id] = {
                    "status": "coverage_changed",
                    "verified": False,
                    "stage": "collection",
                    "classification": "coverage_changed",
                    "reason": "no actual upstream cases were collected",
                    "nodeids": [],
                }
        plan = core.make_plan(
            identity, [entry._asdict() for entry in entries], snapshot, collections
        )
        _write(directory / "plan.json", plan)
        coverage = (
            core.compare_coverage(baseline["plan"], plan)
            if baseline
            else {"baseline": "initial qualification; no prior frozen plan supplied"}
        )
        _write(directory / "coverage.json", coverage)
        for entry in entries:
            if entry.id in results:
                continue
            print(f"Executing frozen upstream entry: {entry.id}", flush=True)
            observed = _invoke(
                runner,
                harness,
                core,
                entry,
                directory,
                "run",
                collections[entry.id]["nodeids"],
            )
            results[entry.id] = _result(
                harness, entry, observed, directory / f"{entry.id}.xml"
            )
        report = {
            "schema": 1,
            "plan_id": plan["plan_id"],
            "identity": identity,
            "entries": results,
        }
        report["gate"] = core.evaluate_gate(plan, report)
        report["qualified"] = report["gate"]["allowed"]
        report["promotion"] = "requires explicit baseline promotion and coverage review"
        _write(directory / "report.json", report)
        print(json.dumps(report["gate"], indent=2), flush=True)
        return 0 if report["qualified"] else 1
    finally:
        runner.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect, freeze and execute version-matched upstream tests",
        allow_abbrev=False,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("run", allow_abbrev=False)
    command.add_argument("--root", type=Path, required=True)
    command.add_argument("--results-dir", type=Path, required=True)
    command.add_argument("--target", choices=("cpu", "890p", "810e"), default="890p")
    command.add_argument(
        "--mode", choices=("regression", "candidate"), default="regression"
    )
    command.add_argument("--scope", action="append", default=[])
    command.add_argument("--upstream-sha", required=True)
    command.add_argument("--sail-sha", required=True)
    command.add_argument("--tested-sail-sha", required=True)
    command.add_argument("--baseline", type=Path)
    observe = commands.add_parser("_pytest", allow_abbrev=False)
    observe.add_argument("--record", type=Path, required=True)
    observe.add_argument("--phase", choices=("collect", "run"), required=True)
    observe.add_argument("--expected", type=Path)
    observe.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "_pytest":
        import pytest

        expected = json.loads(args.expected.read_text()) if args.expected else None
        observer = Observer(args.record, args.phase, expected)
        arguments = (
            args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        )
        if args.phase == "collect":
            arguments = [*arguments, "--collect-only"]
        return int(pytest.main(arguments, plugins=[observer]))
    for name in ("upstream_sha", "sail_sha", "tested_sail_sha"):
        if not re.fullmatch(r"[0-9a-f]{40}", getattr(args, name)):
            parser.error(f"{name} must be an immutable full SHA")
    try:
        return run(args)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import ppu_upstream_reuse as reuse
from tests.upstream_reuse import _reuse_harness as harness

SCRIPT = Path(reuse.__file__).resolve()


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "conftest.py").write_text(
        "import pytest\n"
        "@pytest.fixture(scope='session')\n"
        "def cached():\n    return 7\n"
        "@pytest.fixture\n"
        "def indirect(request):\n    return request.param + 1\n"
        "@pytest.fixture(autouse=True)\n"
        "def choose_cached(request):\n    request.getfixturevalue('cached')\n"
    )
    (tests / "test_example.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('dtype', ['fp16', 'bf16'])\n"
        "@pytest.mark.parametrize('indirect', [1, 2], indirect=True)\n"
        "def test_example(dtype, indirect):\n"
        "    assert dtype in {'fp16', 'bf16'}\n"
        "    assert indirect in {2, 3}\n"
    )
    return root


def observe(source, tmp_path, phase, expected=None, junit=False):
    record = tmp_path / f"{phase}.json"
    command = [
        sys.executable,
        str(SCRIPT),
        "_pytest",
        "--record",
        str(record),
        "--phase",
        phase,
    ]
    if expected is not None:
        path = tmp_path / "expected.json"
        path.write_text(json.dumps(expected))
        command += ["--expected", str(path)]
    command += ["--", "tests/test_example.py", "-q", "-p", "no:cacheprovider"]
    if junit:
        command += [f"--junitxml={tmp_path / 'junit.xml'}", "-o", "junit_family=xunit1"]
    process = subprocess.run(
        command, cwd=source, capture_output=True, text=True, timeout=60
    )
    return process, json.loads(record.read_text())


def entry(path="tests/test_example.py", **kwargs):
    values = dict(
        id="example",
        path=path,
        mode="direct",
        chips=("cpu",),
        category="contract",
        reason="self-contained execution contract",
        min_tests=1,
        markers="",
        keywords="",
        deselect=(),
        env={},
        xfail=(),
        skip_reason="",
    )
    values.update(kwargs)
    return harness.ReuseEntry(**values)


def test_real_collection_records_parameters_and_fixture_definitions(source, tmp_path):
    process, report = observe(source, tmp_path, "collect")
    assert process.returncode == 0, process.stdout + process.stderr
    assert report["complete"]
    assert len(report["nodeids"]) == 4
    assert report["outcomes"] == {}
    assert {item["parameters"]["dtype"] for item in report["items"]} == {"fp16", "bf16"}
    assert {item["parameters"]["indirect"] for item in report["items"]} == {1, 2}
    fixture = report["items"][0]["fixture_definitions"]["indirect"]
    assert fixture["source"] == "tests/conftest.py"
    assert fixture["arguments"] == ["request"]
    assert "choose_cached" in report["items"][0]["fixture_names"]
    assert report["dynamic_fixture_trace"] == "not_collected"


def test_real_execution_matches_frozen_collection(source, tmp_path):
    _, collection = observe(source, tmp_path, "collect")
    process, report = observe(source, tmp_path, "run", collection["nodeids"])
    assert process.returncode == 0, process.stdout + process.stderr
    assert report["complete"]
    assert report["nodeids"] == collection["nodeids"]
    assert set(report["outcomes"].values()) == {"passed"}
    assert len(report["outcomes"]) == 4


def test_parameter_drift_stops_before_running_tests(source, tmp_path):
    _, collection = observe(source, tmp_path, "collect")
    path = source / "tests/test_example.py"
    path.write_text(path.read_text().replace("['fp16', 'bf16']", "['fp16']"))
    process, report = observe(source, tmp_path, "run", collection["nodeids"])
    assert process.returncode != 0
    assert report["outcomes"] == {}
    assert any("frozen execution plan" in reason for reason in report["errors"])


def test_collection_error_remains_unclassified_evidence(source, tmp_path):
    (source / "tests/test_example.py").write_text(
        "raise ImportError('helper API changed')\n"
    )
    process, report = observe(source, tmp_path, "collect")
    assert process.returncode != 0
    assert report["nodeids"] == []
    assert any("helper API changed" in reason for reason in report["errors"])
    assert report["outcomes"] == {}


def test_observer_preserves_failure_setup_error_and_skip(source, tmp_path):
    (source / "tests/test_example.py").write_text(
        "import pytest\n"
        "@pytest.fixture\ndef broken():\n    raise RuntimeError('setup failed')\n"
        "def test_pass():\n    assert True\n"
        "def test_failure():\n    assert False\n"
        "def test_setup(broken):\n    assert True\n"
        "@pytest.mark.skip(reason='unavailable capability')\n"
        "def test_skip():\n    assert True\n"
    )
    process, report = observe(source, tmp_path, "run", junit=True)
    assert process.returncode == 1
    assert report["outcomes"] == {
        "tests/test_example.py::test_pass": "passed",
        "tests/test_example.py::test_failure": "failed",
        "tests/test_example.py::test_setup": "error",
        "tests/test_example.py::test_skip": "skipped",
    }
    result = reuse._result(harness, entry(), report, tmp_path / "junit.xml")
    assert not result["verified"]
    assert result["classification"] == "candidate_failure"


def test_all_skipped_execution_is_not_verified(source, tmp_path):
    (source / "tests/test_example.py").write_text(
        "import pytest\n@pytest.mark.skip(reason='unsupported dtype')\n"
        "def test_skip():\n    assert True\n"
    )
    process, report = observe(source, tmp_path, "run", junit=True)
    assert process.returncode == 0
    result = reuse._result(harness, entry(), report, tmp_path / "junit.xml")
    assert result["passed"] == 0
    assert not result["verified"]


def test_opaque_parameters_are_not_serialized_by_repr():
    class Opaque:
        def __repr__(self):
            raise AssertionError("repr must not be used")

    descriptor = reuse._parameter(Opaque())
    assert "opaque_type" in descriptor
    assert reuse._parameter({"dtype": "bf16", "shape": (2, 3)}) == {
        "dtype": "bf16",
        "shape": [2, 3],
    }


@pytest.mark.parametrize(
    "scope",
    [
        "/tests",
        "tests/../outside",
        "tests//core",
        "tests/core:bad",
        "tests/core\\bad",
        " tests/core",
        "",
    ],
)
def test_scope_rejects_unsafe_paths(source, scope):
    with pytest.raises(ValueError):
        reuse._scope(source, scope)


def test_scope_rejects_symlink(source, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (source / "tests/link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        reuse._scope(source, "tests/link")


def test_candidate_discovery_does_not_reactivate_reviewed_parked_entries(
    source, monkeypatch
):
    parked = entry(skip_reason="reviewed unsupported capability")
    monkeypatch.setattr(harness, "load_manifest", lambda: [parked])
    snapshot = {"files": {"tests/test_example.py": {}, "tests/test_new.py": {}}}
    entries = reuse._entries(harness, snapshot, "cpu", ["tests"], None)
    assert [item.path for item in entries] == ["tests/test_new.py"]


def test_lightweight_end_to_end_plan_collection_and_execution(
    source, tmp_path, monkeypatch
):
    original_load = reuse._load
    harness_path = reuse.ROOT / "tests/upstream_reuse/_reuse_harness.py"
    monkeypatch.setattr(harness, "load_manifest", lambda: [entry()])
    monkeypatch.setattr(
        harness,
        "RUNTIME_SETUP",
        "import sys\nfrom pathlib import Path\nimport pytest\n",
    )
    monkeypatch.setattr(
        reuse,
        "_load",
        lambda path, name: harness
        if path == harness_path
        else original_load(path, name),
    )
    monkeypatch.setattr(
        reuse, "_sha", lambda path: "a" * 40 if path == source else "b" * 40
    )
    args = argparse.Namespace(
        root=source,
        results_dir=tmp_path / "results",
        target="cpu",
        mode="regression",
        scope=[],
        upstream_sha="a" * 40,
        sail_sha="b" * 40,
        tested_sail_sha="b" * 40,
        baseline=None,
    )
    assert reuse.run(args) == 0
    plan = json.loads((args.results_dir / "plan.json").read_text())
    report = json.loads((args.results_dir / "report.json").read_text())
    assert report["qualified"]
    assert report["plan_id"] == plan["plan_id"]
    assert (
        report["entries"]["example"]["nodeids"]
        == plan["collections"]["example"]["nodeids"]
    )
    assert len(report["entries"]["example"]["nodeids"]) == 4
    assert (args.results_dir / "inventory.json").is_file()
    assert (args.results_dir / "coverage.json").is_file()
    frozen = (args.results_dir / "plan.json").read_text()
    with pytest.raises(ValueError, match="overwrite"):
        reuse.run(args)
    assert (args.results_dir / "plan.json").read_text() == frozen


def test_existing_reviewed_failure_rules_are_preserved(source, tmp_path):
    (source / "tests/test_example.py").write_text(
        "def test_pass():\n    assert True\ndef test_reviewed():\n    assert False\n"
    )
    process, report = observe(source, tmp_path, "run", junit=True)
    assert process.returncode == 1
    result = reuse._result(
        harness,
        entry(mode="adapted", xfail=("test_reviewed",)),
        report,
        tmp_path / "junit.xml",
    )
    assert result["verified"]
    assert result["status"] == "passed"
    assert result["classification"] == "reviewed_failure"
    assert result["failures"] == 1
    assert result["outcomes"]["tests/test_example.py::test_reviewed"] == "failed"


def test_exited_parent_does_not_leave_its_process_group_alive(
    source, tmp_path, monkeypatch
):
    import os
    import signal

    lease = tmp_path / "lease"
    pid = tmp_path / "child.pid"
    child = (
        "import fcntl, signal\n"
        f"file = open({str(lease)!r}, 'w')\n"
        "fcntl.flock(file, fcntl.LOCK_EX)\n"
        "print('ready', flush=True)\n"
        "signal.pause()\n"
    )
    (source / "tests/test_example.py").write_text(
        "import os, subprocess, sys\nfrom pathlib import Path\n"
        "def test_exit():\n"
        f"    process = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE, text=True)\n"
        "    assert process.stdout.readline().strip() == 'ready'\n"
        f"    Path({str(pid)!r}).write_text(str(process.pid))\n"
        "    os._exit(7)\n"
    )
    monkeypatch.setattr(
        harness,
        "RUNTIME_SETUP",
        "import sys\nfrom pathlib import Path\nimport pytest\n",
    )
    core = reuse._load(
        SCRIPT.with_name("ppu_upstream_reuse_plan.py"), "orphan_plan_core"
    )
    directory = tmp_path / "observations"
    directory.mkdir()
    runner = harness.UpstreamRunner(source, strict=True, execution_target="cpu")
    try:
        observed = reuse._invoke(runner, harness, core, entry(), directory, "run")
        assert observed["returncode"] == 7
        check = (
            "import fcntl\n"
            f"file = open({str(lease)!r}, 'a')\n"
            "fcntl.flock(file, fcntl.LOCK_EX)\n"
            "print('released')\n"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", check], capture_output=True, text=True, timeout=5
            )
        except subprocess.TimeoutExpired:
            os.kill(int(pid.read_text()), signal.SIGKILL)
            raise
        assert result.returncode == 0 and result.stdout.strip() == "released"
        assert not observed["complete"]
    finally:
        runner.close()

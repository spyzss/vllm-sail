# SPDX-License-Identifier: Apache-2.0
import json
import sys
from pathlib import Path

import pytest

from tests.upstream_reuse._reuse_harness import UpstreamRunner
from tests.upstream_reuse.offline.run import (
    assigned_modules,
    counts_from_events,
    main,
    repository_test_view,
    run_module,
)


def test_whole_file_shards_partition_the_pin():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads(
        (root / "tests/upstream_reuse/offline/whole_files.json").read_text()
    )
    shards = [
        assigned_modules(manifest["upstream_sha"], index, 24) for index in range(1, 25)
    ]
    assert sorted(path for shard in shards for path in shard) == manifest["modules"]

    first, second = manifest["modules"][:2]
    assert list(
        assigned_modules(manifest["upstream_sha"], 1, 1, f"{second},{first}")
    ) == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="distinct modules"):
        assigned_modules(manifest["upstream_sha"], 1, 1, first + "::test_subset")


def test_combined_selection_routes_every_file_once_and_preserves_variants():
    root = Path(__file__).resolve().parents[2] / "tests/upstream_reuse/offline"
    partial = json.loads((root / "partial_files.json").read_text())
    pin = partial["upstream_sha"]
    whole = assigned_modules(pin, 1, 1)
    mixed = assigned_modules(pin, 1, 1, scope="partial")
    assert whole.keys().isdisjoint(mixed)
    assert len(whole) == 466 and len(mixed) == 440
    combined = assigned_modules(pin, 1, 1, scope="all")
    assert combined == whole | mixed
    shards = [
        assigned_modules(pin, n, 24, scope=scope)
        for scope in ("whole", "partial")
        for n in range(1, 25)
    ]
    assert sorted(path for shard in shards for path in shard) == sorted(combined)
    definition, variants = next(iter(partial["parameter_ids"].items()))
    path = definition.partition("::")[0]
    assert mixed[path][definition] == {f"{definition}[{v}]" for v in variants}
    sample = f"{next(iter(whole))},{path}"
    assert len(assigned_modules(pin, 1, 1, sample, "all")) == 2
    with pytest.raises(ValueError, match="distinct modules"):
        assigned_modules(pin, 1, 1, sample, "partial")


def test_partial_reports_flag_missing_variants_and_ignore_unselected_ones(tmp_path):
    definition = "tests/test_mixed.py::test_case"
    first, second, excluded = [f"{definition}[{v}]" for v in ("one", "two", "other")]
    other = "tests/test_mixed.py::test_other"
    selection = {definition: frozenset({first, second}), other: None}
    path = tmp_path / "events.jsonl"
    events = [
        {"event": "collected", "nodes": [first]},
        {"event": "deselected", "nodes": [excluded]},
    ]
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    counts = counts_from_events(path, selection)
    assert counts["missing"] == sorted([second, other])
    assert counts["unexpected"] == []
    assert counts["collection_issues"] == 2


def test_connected_shard_keeps_a_flat_report_and_separate_pytest_details(
    tmp_path, monkeypatch
):
    manifest = (
        Path(__file__).resolve().parents[1] / "upstream_reuse/offline/whole_files.json"
    )
    data = json.loads(manifest.read_text())
    module = data["modules"][0]
    source = tmp_path / "upstream"
    (source / module).parent.mkdir(parents=True)
    (source / module).write_text("def test_case(): pass\n")
    (source / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--optional', action='store_true')\n"
    )
    results = tmp_path / "artifacts" / "reuse"
    results.mkdir(parents=True)
    details = tmp_path / "details"
    monkeypatch.setenv("VLLM_SOURCE_ROOT", str(source))
    monkeypatch.setenv("REUSE_RESULTS_DIR", str(results))
    monkeypatch.setenv("REUSE_CANDIDATE_FILES", module)
    monkeypatch.setenv("EXPECTED_VLLM_COMMIT", data["upstream_sha"])
    monkeypatch.setenv("TESTED_SAIL_COMMIT", "a" * 40)
    monkeypatch.setenv("EXPECTED_SAIL_COMMIT", "b" * 40)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--scope",
            "whole",
            "--shard",
            "1",
            "--shards",
            "1",
            "--details-dir",
            str(details),
        ],
    )
    assert main() == 0
    report = json.loads((results / "extended-report.json").read_text())
    assert list(results.iterdir()) == [results / "extended-report.json"]
    assert report["modules"] == [module]
    assert report["scope"] == "whole" and report["shard"] == 1
    assert report["results"][0]["collected"] == report["results"][0]["passed"] == 1
    assert (details / "0" / "events.jsonl").is_file()


def test_offline_view_exposes_pinned_repository_inputs_without_source_package(tmp_path):
    for name in ("tests", "rust", "vllm", ".git"):
        (tmp_path / name).mkdir()
    (tmp_path / "setup.py").write_text("# pinned package metadata")
    runner = UpstreamRunner(tmp_path, strict=True)
    try:
        view = repository_test_view(runner)
        assert (view / "setup.py").samefile(tmp_path / "setup.py")
        assert (view / "rust").samefile(tmp_path / "rust")
        assert (view / "tests").is_dir()
        assert not (view / "vllm").exists()
        assert not (view / ".git").exists()
    finally:
        runner.close()


def test_endpoint_fixture_entry_point_is_visible_to_its_test(tmp_path):
    pytest.importorskip("setuptools")
    module = "tests/plugins_tests/test_endpoint_plugins.py"
    plugin = tmp_path / "tests/plugins/vllm_add_dummy_endpoint_plugin"
    plugin.mkdir(parents=True)
    (plugin / "probe_endpoint.py").write_text("name = 'local example'\n")
    (plugin / "setup.py").write_text(
        "from setuptools import setup\n"
        "setup(name='example-endpoint', version='1', py_modules=['probe_endpoint'], "
        "entry_points={'vllm.endpoint_plugins': ['sample = probe_endpoint:name']})\n"
    )
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--optional', action='store_true')\n"
    )
    (tmp_path / module).parent.mkdir()
    (tmp_path / module).write_text(
        "from importlib.metadata import entry_points\n"
        "def test_example():\n"
        "    (entry,) = entry_points(group='vllm.endpoint_plugins', name='sample')\n"
        "    assert entry.load() == 'local example'\n"
    )
    result = run_module(tmp_path, module, tmp_path / "reports")
    assert result["status"] == "passed" and result["passed"] == 1


def test_whole_file_probe_records_hidden_child_skip_and_partial_pass(tmp_path):
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n"
        "    parser.addoption('--optional', action='store_true')\n"
    )
    module = "test_probe.py"
    (tmp_path / module).write_text(
        "import os, pytest\n"
        "def test_ok(): pass\n"
        "def test_child():\n"
        "    pid = os.fork()\n"
        "    if pid == 0:\n"
        "        try: pytest.skip('requires two devices')\n"
        "        except pytest.skip.Exception: os._exit(0)\n"
        "    assert os.waitpid(pid, 0)[1] == 0\n"
    )
    result = run_module(tmp_path, module, tmp_path / "reports")
    assert (
        result["status"],
        result["exit_code"],
        result["collected"],
        result["passed"],
    ) == (
        "not_passed",
        0,
        2,
        1,
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "reports/events.jsonl").read_text().splitlines()
    ]
    assert {
        "event": "fork_skip",
        "node": "test_probe.py::test_child",
        "reason": "requires two devices",
    } in events

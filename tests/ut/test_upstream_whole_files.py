# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from tests.upstream_reuse._reuse_harness import UpstreamRunner
from tests.upstream_reuse.whole_files.run import (
    assigned_modules,
    repository_test_view,
    run_module,
)


def test_whole_file_shards_partition_the_pin():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads(
        (root / "tests/upstream_reuse/whole_files/manifest.json").read_text()
    )
    shards = [
        assigned_modules(manifest["upstream_sha"], index, 24) for index in range(1, 25)
    ]
    assert sorted(path for shard in shards for path in shard) == manifest["modules"]

    first, second = manifest["modules"][:2]
    assert assigned_modules(manifest["upstream_sha"], 1, 1, f"{second},{first}") == [
        first,
        second,
    ]
    with pytest.raises(ValueError, match="whole files"):
        assigned_modules(manifest["upstream_sha"], 1, 1, first + "::test_subset")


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

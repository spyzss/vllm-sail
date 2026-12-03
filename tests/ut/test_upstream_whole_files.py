# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

from tests.upstream_reuse.whole_files.run import assigned_modules, run_module


def test_whole_file_shards_partition_the_pin():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads(
        (root / "tests/upstream_reuse/whole_files/manifest.json").read_text()
    )
    shards = [
        assigned_modules(manifest["upstream_sha"], index, 24) for index in range(1, 25)
    ]
    assert sorted(path for shard in shards for path in shard) == manifest["modules"]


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

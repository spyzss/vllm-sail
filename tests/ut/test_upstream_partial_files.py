# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys

import pytest

from tests.upstream_reuse.partial_files.sail_partial_selection import (
    MANIFEST,
    read_nodes,
)


def test_partial_manifest_matches_the_audit_pin():
    pin = json.loads(MANIFEST.read_text())["upstream_sha"]
    assert len(pin) == 40 and int(pin, 16) > 0
    nodes = read_nodes(MANIFEST, pin)
    assert len(nodes) == 5395
    assert len({node.split("::")[0] for node in nodes}) == 458
    with pytest.raises(ValueError, match="does not match"):
        read_nodes(MANIFEST, "different-revision")


def test_partial_collection_preserves_parameters_and_excludes_other_definitions(
    tmp_path,
):
    suite = tmp_path / "tests"
    suite.mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (suite / "test_excluded.py").write_text("raise RuntimeError('out of scope')\n")
    (suite / "test_mixed.py").write_text(
        "import pytest\n"
        "def pytest_generate_tests(metafunc):\n"
        "    assert metafunc.function.__name__ != 'test_excluded'\n"
        "def test_excluded(): raise AssertionError\n"
        "def test_selected(): pass\n"
        "class TestGroup:\n"
        "    @pytest.mark.parametrize('v', [1, 2], ids=['case::1', 'case[2]'])\n"
        "    def test_selected(self, v): assert v > 0\n"
        "class TestOther:\n"
        "    def test_selected(self): raise AssertionError\n"
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "upstream_sha": "pin",
                "modules": {
                    "tests/test_mixed.py": ["TestGroup::test_selected", "test_selected"]
                },
            }
        )
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests",
            "-p",
            "sail_partial_selection",
            "--sail-partial-manifest",
            str(manifest),
            "-v",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(MANIFEST.parent),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "EXPECTED_VLLM_COMMIT": "pin",
        },
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert result.returncode == 0, result.stdout
    assert "3 passed" in result.stdout
    assert "test_selected[case::1] PASSED" in result.stdout
    assert "test_selected[case[2]] PASSED" in result.stdout

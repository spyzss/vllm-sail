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
    assert len(nodes) == 5124
    assert len({node.split("::")[0] for node in nodes}) == 440
    restricted = [variants for variants in nodes.values() if variants is not None]
    assert len(restricted) == 22
    assert sum(map(len, restricted)) == 166
    with pytest.raises(ValueError, match="does not match"):
        read_nodes(MANIFEST, "different-revision")


@pytest.mark.parametrize(
    ("name", "ids"),
    [("test_typo", ["case"]), ("test_selected", []), ("test_selected", ["x", "x"])],
)
def test_invalid_parameter_selection_is_rejected(tmp_path, name, ids):
    module = "tests/test_mixed.py"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "upstream_sha": "pin",
                "modules": {module: ["test_selected"]},
                "parameter_ids": {f"{module}::{name}": ids},
            }
        )
    )
    with pytest.raises(ValueError, match="Invalid parameter IDs"):
        read_nodes(manifest, "pin")


def test_partial_collection_preserves_parameters_and_excludes_other_definitions(
    tmp_path,
):
    suite = tmp_path / "tests"
    suite.mkdir()
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "conftest.py").write_text(
        "def pytest_itemcollected(item):\n"
        "    assert not item.nodeid.endswith(('[case[2]-extra]', '[skipped]'))\n"
    )
    (suite / "test_excluded.py").write_text("raise RuntimeError('out of scope')\n")
    (suite / "test_mixed.py").write_text(
        "import pytest\n"
        "def pytest_generate_tests(metafunc):\n"
        "    assert metafunc.function.__name__ != 'test_excluded'\n"
        "def test_excluded(): raise AssertionError\n"
        "@pytest.mark.parametrize('v', [3, 4])\n"
        "def test_selected(v): assert v > 0\n"
        "class TestGroup:\n"
        "    @pytest.mark.parametrize('v', [1, 2, 0, -1],\n"
        "        ids=['case::1', 'case[2]', 'case[2]-extra', 'skipped'])\n"
        "    def test_selected(self, v):\n"
        "        if v < 0: pytest.skip('excluded variant')\n"
        "        assert v > 0\n"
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
                "parameter_ids": {
                    "tests/test_mixed.py::TestGroup::test_selected": [
                        "case::1",
                        "case[2]",
                    ]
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
    assert "4 passed" in result.stdout
    assert "test_selected[case::1] PASSED" in result.stdout
    assert "test_selected[case[2]] PASSED" in result.stdout

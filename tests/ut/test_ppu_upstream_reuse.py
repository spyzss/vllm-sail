# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "scripts/ci/ppu_upstream_reuse.py"
SUITE = Path("tests/v1/core/prefix_cache")


def run_reuse(root, blacklist=None):
    (root / "blacklist.json").write_text(json.dumps(blacklist or {}))
    return subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--blacklist",
            "blacklist.json",
            "--junit-xml",
            "pytest.xml",
        ],
        cwd=root,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_reuse_discovers_new_and_renamed_tests_and_excludes_only_exact_paths(tmp_path):
    suite = tmp_path / SUITE
    subset = suite / "nested"
    subset.mkdir(parents=True)
    (tmp_path / "tests/__init__.py").touch()
    (tmp_path / "tests/helper.py").write_text("CONTENTS = 42\n")
    (tmp_path / "tests/test_outside.py").write_text("raise RuntimeError('outside')\n")
    (suite / "test_original.py").write_text(
        "from tests.helper import CONTENTS\n"
        "import pytest\n"
        "@pytest.mark.parametrize('value', [41, 42])\n"
        "def test_contents(value):\n"
        "    assert value <= CONTENTS\n"
    )
    excluded = suite / "test_limit.py"
    excluded.write_text("raise RuntimeError('known import failure')\n")
    (subset / excluded.name).write_text("def test_same_basename():\n    pass\n")
    entry = {str(SUITE / excluded.name): {"reason": "Known limit", "evidence": "run"}}

    result = run_reuse(tmp_path, entry)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed" in result.stdout
    assert "Known limit (run)" in result.stdout
    assert {
        case.get("file")
        for case in ElementTree.parse(tmp_path / "pytest.xml").iter("testcase")
    } == {
        str(SUITE / "test_original.py"),
        str(SUITE / "nested/test_limit.py"),
    }

    excluded.rename(suite / "test_renamed.py")
    (suite / "added_test.py").write_text("def test_new_file():\n    pass\n")
    result = run_reuse(tmp_path, entry)
    assert result.returncode != 0
    assert f"Upstream blacklist path absent: {SUITE}/test_limit.py" in result.stdout
    assert "test_renamed.py" in result.stdout
    assert "4 passed" in result.stdout


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("def test_failure():\n    assert False\n", "1 failed"),
        ("", "no tests ran"),
        (
            "import pytest\n@pytest.mark.skip\ndef test_skip():\n    pass\n",
            "did not pass any tests",
        ),
        (
            "import pytest\n@pytest.mark.xfail\ndef test_xpass():\n    pass\n",
            "did not pass any tests",
        ),
    ],
)
def test_reuse_fails_without_effective_pass(tmp_path, contents, message):
    suite = tmp_path / SUITE
    suite.mkdir(parents=True)
    (suite / "test_sample.py").write_text(contents)
    result = run_reuse(tmp_path)
    assert result.returncode != 0
    assert message in result.stdout
    assert (tmp_path / "pytest.xml").is_file()


def test_reuse_requires_suite_and_valid_blacklist(tmp_path):
    result = run_reuse(tmp_path)
    assert result.returncode != 0
    assert "Missing upstream test directory" in result.stderr

    (tmp_path / SUITE).mkdir(parents=True)
    entry = {"reason": "Known limit", "evidence": "run"}
    result = run_reuse(tmp_path, {str(SUITE / "../test_outside.py"): entry})
    assert result.returncode != 0
    assert "Blacklist path must name a Python file" in result.stderr

    result = run_reuse(tmp_path, {str(SUITE / "test_sample.py"): {"reason": "limit"}})
    assert result.returncode != 0
    assert "needs a reason and evidence" in result.stderr

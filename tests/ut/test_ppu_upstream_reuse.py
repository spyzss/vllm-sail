# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "scripts/ci/ppu_upstream_reuse.py"


def write_file(root, path, contents):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(contents, encoding="utf-8")


def run_reuse(root, modules, selected=""):
    for name, files in modules.items():
        write_file(root, f"modules/{name}.json", json.dumps(files))
    args = [
        sys.executable,
        str(RUNNER),
        "--modules-dir",
        "modules",
        "--module",
        selected,
        "--results-dir",
        "results",
    ]
    return subprocess.run(
        args,
        cwd=root,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        capture_output=True,
        text=True,
        check=False,
    )


def read_results(root):
    return json.loads((root / "results/report.json").read_text())["results"]


def test_logs_files_by_module_and_reuses_shared_results(tmp_path):
    kv = "tests/test_kv.py"
    shared = "tests/test_cache_shared.py"
    prefix = "tests/test_prefix.py"
    for path in (kv, shared, prefix):
        write_file(tmp_path, path, "def test_ok():\n    pass\n")
    result = run_reuse(
        tmp_path, {"kv_cache": [kv, shared], "prefix_cache": [prefix, shared]}
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert list(read_results(tmp_path)) == [kv, shared, prefix]
    lines = [
        line
        for line in result.stdout.splitlines()
        if "Upstream reuse module " in line or line.startswith("Running whole")
    ]
    assert lines == [
        "=== Upstream reuse module kv_cache (2 files) ===",
        f"Running whole upstream file: {kv}",
        f"Running whole upstream file: {shared}",
        "Upstream reuse module kv_cache: 2 passed",
        "=== Upstream reuse module prefix_cache (2 files) ===",
        f"Running whole upstream file: {prefix}",
        "Upstream reuse module prefix_cache: 2 passed",
    ]


def test_runs_entire_selected_files_and_shared_fixtures(tmp_path):
    kv = "tests/worker/test_kv.py"
    other = "tests/elsewhere/test_prefix.py"
    write_file(tmp_path, "tests/__init__.py", "")
    write_file(tmp_path, "tests/helper.py", "CONTENTS = 42\n")
    write_file(tmp_path, "tests/test_outside.py", "raise RuntimeError('outside')\n")
    write_file(
        tmp_path,
        kv,
        "import pytest\nfrom tests.helper import CONTENTS\n"
        "@pytest.mark.parametrize('value', [41, 42])\n"
        "def test_contents(value):\n    assert value <= CONTENTS\n"
        "def test_other():\n    assert CONTENTS == 42\n",
    )
    write_file(tmp_path, other, "def test_prefix():\n    pass\n")
    modules = {"kv_cache": [kv], "prefix_cache": [other]}

    selected = run_reuse(tmp_path, modules, selected="kv_cache")
    assert selected.returncode == 0, selected.stdout + selected.stderr
    results = read_results(tmp_path)
    assert set(results) == {kv}
    assert results[kv]["passed"] == 3
    assert (
        len(list(ElementTree.parse(tmp_path / "results/pytest.xml").iter("testcase")))
        == 3
    )

    normal = run_reuse(tmp_path, modules)
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert {
        path: result["passed"] for path, result in read_results(tmp_path).items()
    } == {kv: 3, other: 1}


@pytest.mark.parametrize("selected", ["kv_cache", ""])
def test_files_do_not_share_pytest_process_state(tmp_path, selected):
    first = "tests/test_cache_write.py"
    second = "tests/test_cache_read.py"
    prefix = "tests/test_prefix.py"
    write_file(
        tmp_path,
        first,
        "import os\ndef test_write():\n    os.environ['REUSE_TEST_PROCESS_STATE'] = '1'\n",
    )
    write_file(
        tmp_path,
        second,
        "import os\ndef test_read():\n    assert 'REUSE_TEST_PROCESS_STATE' not in os.environ\n",
    )
    write_file(tmp_path, prefix, "def test_prefix():\n    pass\n")
    result = run_reuse(
        tmp_path,
        {"kv_cache": [first, second], "prefix_cache": [prefix]},
        selected=selected,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = [first, second] if selected else [first, second, prefix]
    assert list(read_results(tmp_path)) == expected
    assert [
        line for line in result.stdout.splitlines() if line.startswith("Running whole")
    ] == [f"Running whole upstream file: {file}" for file in expected]
    assert len(ElementTree.parse(tmp_path / "results/pytest.xml").getroot()) == len(
        expected
    )


def test_diagnostic_keeps_running_after_collection_error_and_crash(tmp_path):
    modules = {
        "kv_cache": [
            "tests/test_collection.py",
            "tests/test_crash.py",
            "tests/test_pass.py",
            "tests/test_missing.py",
            "tests/test_skip.py",
        ]
    }
    write_file(
        tmp_path, "tests/test_collection.py", "raise ImportError('missing fixture')\n"
    )
    write_file(
        tmp_path,
        "tests/test_crash.py",
        "import os, signal\ndef test_crash():\n    os.kill(os.getpid(), signal.SIGKILL)\n",
    )
    write_file(tmp_path, "tests/test_pass.py", "def test_ok():\n    pass\n")
    write_file(
        tmp_path,
        "tests/test_skip.py",
        "import pytest\npytest.skip('platform requirement', allow_module_level=True)\n",
    )
    result = run_reuse(tmp_path, modules, selected="kv_cache")
    assert result.returncode == 1, result.stdout + result.stderr
    assert {
        path: result["status"] for path, result in read_results(tmp_path).items()
    } == {
        "tests/test_collection.py": "error",
        "tests/test_crash.py": "crash",
        "tests/test_pass.py": "passed",
        "tests/test_missing.py": "missing",
        "tests/test_skip.py": "skipped",
    }


@pytest.mark.parametrize(
    "contents",
    [
        "",
        "def test_fail():\n    assert False\n",
        "import pytest\n@pytest.mark.skip\ndef test_skipped():\n    pass\n",
        "import pytest\n@pytest.mark.xfail\ndef test_unexpected_pass():\n    pass\n",
    ],
)
def test_does_not_pass_a_module_without_an_effective_pass(tmp_path, contents):
    write_file(tmp_path, "tests/test_kv.py", contents)
    write_file(tmp_path, "tests/test_prefix.py", "def test_prefix():\n    pass\n")
    module_lists = {
        "kv_cache": ["tests/test_kv.py"],
        "prefix_cache": ["tests/test_prefix.py"],
    }
    result = run_reuse(tmp_path, module_lists)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "module kv_cache did not pass any tests" in result.stdout
    assert "Upstream reuse module prefix_cache: 1 passed" in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        "/tests/test_kv.py",
        "tests/../test_kv.py",
        "tests/test_kv.py::test_skip_a_variant",
        "tests/helper.py",
        "tests/test_kv\n.py",
    ],
)
def test_module_paths_must_be_relative_whole_test_files(tmp_path, path):
    result = run_reuse(tmp_path, {"kv_cache": [path]})
    assert result.returncode == 2
    assert "Expected an upstream pytest file" in result.stderr


@pytest.mark.parametrize(
    "manifest",
    [None, {}, "tests/test_kv.py", [], [3], [{"path": "tests/test_kv.py"}]],
)
def test_module_requires_a_nonempty_json_array_of_paths(tmp_path, manifest):
    result = run_reuse(tmp_path, {"kv_cache": manifest})
    assert result.returncode == 2
    assert "Expected a non-empty JSON array of test paths" in result.stderr


def test_invalid_json_identifies_the_module_list(tmp_path):
    write_file(tmp_path, "modules/kv_cache.json", '["tests/test_kv.py",]')
    result = run_reuse(tmp_path, {})
    assert result.returncode == 2
    assert "Invalid module JSON in modules/kv_cache.json" in result.stderr

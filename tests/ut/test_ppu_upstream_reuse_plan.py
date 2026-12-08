# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/ppu_upstream_reuse_plan.py"
SPEC = importlib.util.spec_from_file_location("ppu_upstream_reuse_plan", SCRIPT)
reuse = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reuse)
IDENTITY = dict(
    upstream_sha="a" * 40, sail_sha="b" * 40, target="cpu", mode="candidate"
)
PATH = "tests/core/test_example.py"


def build(tmp_path, *, path=PATH, cases=("test_a", "test_b"), **metadata):
    root = tmp_path / "upstream"
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("raise RuntimeError('never import')\n")
    nodes = [f"{path}::{case}" for case in cases]
    entry = {"id": "example", "path": path, "min_tests": 1, **metadata}
    collection = {"example": {"returncode": 0, "nodeids": nodes, "errors": []}}
    return reuse.make_plan(IDENTITY, [entry], reuse.inventory(root), collection)


def report(plan, **changes):
    nodes = plan["collections"]["example"]["nodeids"]
    row = dict(
        status="passed",
        verified=True,
        returncode=0,
        passed=len(nodes),
        collected=len(nodes),
        failures=0,
        errors=0,
        skipped=0,
        nodeids=nodes,
        outcomes={node: "passed" for node in nodes},
        skip_details={},
    )
    row.update(changes)
    return dict(
        schema=1,
        plan_id=plan["plan_id"],
        identity=copy.deepcopy(plan["identity"]),
        entries={"example": row},
    )


def refreeze(plan):
    return reuse.make_plan(
        plan["identity"], plan["entries"], plan["inventory"], plan["collections"]
    )


def promote(plan, **options):
    return reuse.promote_baseline(plan, report(plan), reviewer="Reviewer", **options)


def test_inventory_hashes_only_tests_and_ancestor_fixtures(tmp_path):
    plan = build(tmp_path)
    root = tmp_path / "upstream"
    fixtures = ["conftest.py", "tests/conftest.py", "tests/core/conftest.py"]
    for name in [*fixtures, "tests/core/helper.py", "tests/core/extra_test.py"]:
        (root / name).write_text("raise RuntimeError('never import')\n")
    (root / "tests/elsewhere").mkdir()
    (root / "tests/elsewhere/conftest.py").write_text("pass\n")
    files = reuse.inventory(root)["files"]
    assert set(files) == {PATH, "tests/core/extra_test.py"}
    assert set(files[PATH]["conftest"]) == set(fixtures)
    assert files[PATH]["sha256"] == plan["inventory"]["files"][PATH]["sha256"]


@pytest.mark.parametrize(
    "where",
    "root parent tests tests/dir tests/test_link.py conftest.py tests/helper.py".split(),
)
def test_inventory_rejects_symlinks(tmp_path, where):
    root = tmp_path / "upstream"
    (root / "tests").mkdir(parents=True)
    if where in {"root", "parent"}:
        link = tmp_path / "alias"
        link.symlink_to(root if where == "root" else tmp_path)
        root = link if where == "root" else link / "upstream"
    else:
        link = root / where
        if link.is_dir():
            link.rmdir()
        link.symlink_to(tmp_path if where in {"tests", "tests/dir"} else SCRIPT)
    with pytest.raises((ValueError, OSError)):
        reuse.inventory(root)


@pytest.mark.parametrize(
    "path",
    "/tests/test_bad.py tests/../test_bad.py tests//test_bad.py tests/./test_bad.py tests\\test_bad.py other/test_bad.py".split(),
)
def test_plan_rejects_unsafe_paths(tmp_path, path):
    plan = build(tmp_path)
    plan["entries"][0]["path"] = path
    with pytest.raises(ValueError):
        refreeze(plan)


@pytest.mark.parametrize("kind", "id selection cross_entry collection fixture".split())
def test_plan_rejects_duplicates_and_nonancestor_fixtures(tmp_path, kind):
    plan = build(tmp_path)
    entry = plan["entries"][0]
    node = plan["collections"]["example"]["nodeids"][0]
    if kind == "id":
        plan["entries"].append(copy.deepcopy(entry))
    elif kind in {"selection", "cross_entry"}:
        entry["nodeids"] = [node, node] if kind == "selection" else [node]
        if kind == "cross_entry":
            plan["entries"].append({**entry, "id": "other"})
    elif kind == "collection":
        plan["collections"]["example"]["nodeids"].append(node)
    else:
        fixtures = plan["inventory"]["files"][PATH]["conftest"]
        fixtures["tests/other/conftest.py"] = "a" * 64
    with pytest.raises(ValueError):
        refreeze(plan)


@pytest.mark.parametrize(
    "kind", "plan report_plan_id identity digest sha target mode".split()
)
def test_gate_rejects_digest_identity_and_enum_tampering(tmp_path, kind):
    plan = build(tmp_path)
    result = report(plan)
    if kind == "plan":
        plan["identity"]["sail_sha"] = "c" * 40
    elif kind in {"digest", "report_plan_id"}:
        (plan if kind == "digest" else result)["plan_id"] = "c" * 64
    elif kind == "identity":
        result["identity"]["environment"] = {"image": "different"}
    else:
        plan["identity"]["upstream_sha" if kind == "sha" else kind] = "invalid"
        with pytest.raises(ValueError):
            refreeze(plan)
    assert not reuse.evaluate_gate(plan, result)["allowed"]


@pytest.mark.parametrize(
    "changes",
    [
        {"passed": 0, "skipped": 2},
        {"passed": 1},
        {"nodeids": [PATH + "::test_a"]},
        {"returncode": -9},
        {"returncode": 2},
        {"returncode": 5},
        {"verified": False},
        {"verified": 1},
        {"passed": True},
        {"status": "not_run"},
        {"status": "failed"},
        {"status": "coverage_changed"},
        {"status": "unclassified"},
        {"passed": 1, "errors": 1, "returncode": 1},
        {"passed": 1, "failures": 1, "returncode": 1},
    ],
)
def test_gate_rejects_invalid_execution_without_claiming_regression(tmp_path, changes):
    plan = build(tmp_path)
    gate = reuse.evaluate_gate(plan, report(plan, **changes))
    assert not gate["allowed"] and "product regression" not in str(gate["reasons"])


@pytest.mark.parametrize(
    "kind",
    "empty failed errors missing_collection empty_plan min_tests missing_entry extra_entry".split(),
)
def test_gate_rejects_incomplete_collection_or_report(tmp_path, kind):
    plan = build(tmp_path)
    result = report(plan)
    if kind in {"empty", "failed", "errors"}:
        fields = dict(
            empty=("nodeids", []),
            failed=("returncode", 4),
            errors=("errors", ["ImportError\ntraceback"]),
        )
        field, value = fields[kind]
        plan["collections"]["example"][field] = value
    elif kind == "missing_collection":
        plan["collections"] = {}
    elif kind == "empty_plan":
        plan["entries"], plan["collections"], result["entries"] = [], {}, {}
    elif kind == "min_tests":
        plan["entries"][0]["min_tests"] = 3
    elif kind == "missing_entry":
        result["entries"] = {}
    else:
        result["entries"]["other"] = copy.deepcopy(result["entries"]["example"])
    plan = refreeze(plan)
    result["plan_id"] = plan["plan_id"]
    assert not reuse.evaluate_gate(plan, result)["allowed"]


def test_gate_accepts_pass_and_only_verified_skip_xfail_exceptions(tmp_path):
    rules = [{"nodeid": "*", "reason": "known", "max_count": 1}]
    plan = build(tmp_path, allowed_skips=rules, xfail=("test_b",), chips=("cpu",))
    assert plan["entries"][0]["xfail"] == ["test_b"] and plan == refreeze(plan)
    assert reuse.evaluate_gate(plan, report(plan)) == {"allowed": True, "reasons": []}
    for field, code in (("skipped", 0), ("failures", 1)):
        result = report(plan, passed=1, returncode=code, **{field: 1})
        node = plan["collections"]["example"]["nodeids"][-1]
        result["entries"]["example"]["outcomes"][node] = (
            "skipped" if field == "skipped" else "failed"
        )
        if field == "skipped":
            result["entries"]["example"]["skip_details"][node] = {
                "reason": "known unsupported variant",
                "type": "pytest.skip",
            }
        assert reuse.evaluate_gate(plan, result)["allowed"]
        result["entries"]["example"]["verified"] = False
        assert not reuse.evaluate_gate(plan, result)["allowed"]


def test_coverage_and_fixture_drift_require_only_explicit_coverage_approval(tmp_path):
    before = build(tmp_path / "old")
    (tmp_path / "old/upstream/tests/core/conftest.py").write_text("pass\n")
    before["inventory"] = reuse.inventory(tmp_path / "old/upstream")
    before = refreeze(before)
    baseline = promote(before)
    changed = build(tmp_path / "new")
    root = tmp_path / "new/upstream"
    (root / PATH).write_text("def test_a(): assert True\n")
    (root / "tests/core/conftest.py").write_text("VALUE = 1\n")
    changed["inventory"] = reuse.inventory(root)
    changed = refreeze(changed)
    result = promote(changed, previous=baseline)
    assert result["coverage"]["changed_files"] == [PATH]
    assert PATH in result["coverage"]["conftest_changes"]
    candidates = [
        build(tmp_path / "moved", path="tests/core/test_moved.py"),
        build(tmp_path / "deleted", cases=("test_a",)),
    ]
    assert reuse.compare_coverage(before, candidates[0])["renames"]
    for candidate in candidates:
        diff = reuse.compare_coverage(before, candidate)
        nodes = before["collections"]["example"]["nodeids"]
        assert diff["removed"] == (nodes if diff["renames"] else [nodes[1]])
        if diff["renames"]:
            assert diff["removed_files"] == [PATH] and diff["added"]
        with pytest.raises(ValueError, match="approve_coverage"):
            promote(candidate, previous=baseline)
        approved = promote(candidate, previous=baseline, approve_coverage=True)
        assert approved["previous_baseline_id"] == baseline["baseline_id"]


@pytest.mark.parametrize(
    "kind", "failed no_report reviewer baseline_digest baseline_report".split()
)
def test_invalid_evidence_cannot_be_promoted(tmp_path, kind):
    plan = build(tmp_path)
    result, previous = report(plan), promote(plan)
    if kind == "baseline_digest":
        previous["reviewer"] = "Tampered"
    elif kind == "baseline_report":
        previous["report"]["entries"]["example"]["passed"] = 0
        previous["baseline_id"] = reuse._digest(previous, "baseline_id")
    elif kind == "failed":
        result["entries"]["example"]["status"] = "failed"
    elif kind == "no_report":
        result = {}
    reviewer = " " if kind == "reviewer" else "Reviewer"
    with pytest.raises(ValueError):
        reuse.promote_baseline(plan, result, reviewer=reviewer, previous=previous)


def test_cli_is_strict_and_never_overwrites_artifacts(tmp_path):
    plan = build(tmp_path)
    p, r, b = (tmp_path / name for name in ("p.json", "r.json", "b.json"))
    p.write_text(json.dumps(plan))
    r.write_text(json.dumps(report(plan)))

    def cli(command, **options):
        args = [sys.executable, str(SCRIPT), command]
        for key, value in options.items():
            args.append("--" + key.replace("_", "-"))
            if value is not True:
                args.append(str(value))
        return subprocess.run(args, capture_output=True, text=True).returncode

    out = tmp_path / "inventory.json"
    assert cli("inventory", root=tmp_path / "upstream", output=out) == 0
    assert cli("compare", previous_plan=p, plan=p, output=tmp_path / "diff.json") == 0
    args = dict(plan=p, report=r, reviewer="Reviewer", output=b)
    assert cli("promote", **args) == 0
    saved = b.read_bytes()
    assert cli("promote", **args) == 2 and b.read_bytes() == saved
    args["output"] = tmp_path / "next.json"
    out = tmp_path / "bad.json"
    assert cli("promote", **args, unknown=True) == 2
    assert cli("inventory", roo=tmp_path / "upstream", output=out) == 2
    assert cli("promote", **args, previous_baseline=b, approve_coverage=True) == 0
    linked = tmp_path / "link.json"
    linked.symlink_to(p)
    assert cli("compare", previous_plan=linked, plan=p, output=out) == 2
    r.write_text('{"schema":1,"schema":1}')
    assert cli("promote", **{**args, "output": out}) == 2


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "empty",
        "partial",
        "contradictory",
        "wrong_xfail",
        "missing_skip",
        "skip_bound",
    ],
)
def test_gate_independently_checks_node_evidence(tmp_path, kind):
    rules = [{"nodeid": "*", "reason": "known", "max_count": 1}]
    plan = build(tmp_path, xfail=("test_a",), allowed_skips=rules)
    result = report(plan)
    row = result["entries"]["example"]
    nodes = row["nodeids"]
    if kind == "missing":
        del row["outcomes"]
    elif kind == "empty":
        row["outcomes"] = {}
    elif kind == "partial":
        del row["outcomes"][nodes[0]]
    elif kind == "contradictory":
        row["outcomes"] = dict.fromkeys(nodes, "skipped")
    elif kind == "wrong_xfail":
        row.update(passed=1, failures=1, returncode=1)
        row["outcomes"][nodes[1]] = "failed"
    elif kind == "missing_skip":
        row.update(passed=1, skipped=1)
        row["outcomes"][nodes[1]] = "skipped"
    else:
        extended = build(
            tmp_path / "extended",
            cases=("test_a", "test_b", "test_c"),
            allowed_skips=rules,
        )
        plan, result = extended, report(extended, passed=1, skipped=2)
        row = result["entries"]["example"]
        for node in row["nodeids"][1:]:
            row["outcomes"][node] = "skipped"
            row["skip_details"][node] = {
                "reason": "known restriction",
                "type": "pytest.skip",
            }
    assert not reuse.evaluate_gate(plan, result)["allowed"]
    with pytest.raises(ValueError):
        reuse.promote_baseline(plan, result, reviewer="Reviewer")


@pytest.mark.parametrize(
    "kind", ["revoked", "wrong_plan", "missing_coverage", "inconsistent_nodes"]
)
def test_baseline_revalidates_coverage_approval_and_linkage(tmp_path, kind):
    before = promote(build(tmp_path / "before"))
    after = promote(
        build(tmp_path / "after", cases=("test_a",)),
        previous=before,
        approve_coverage=True,
    )
    if kind == "revoked":
        after["approve_coverage"] = False
    elif kind == "wrong_plan":
        after["coverage"]["plan_id"] = "f" * 64
    elif kind == "missing_coverage":
        after["coverage"] = None
    else:
        after["coverage"]["removed"] = after["plan"]["collections"]["example"][
            "nodeids"
        ]
    after["baseline_id"] = reuse._digest(after, "baseline_id")
    with pytest.raises(ValueError):
        reuse.validate_baseline(after)


def test_parameter_drift_is_reported_without_claiming_semantic_failure(tmp_path):
    before = build(tmp_path / "before")
    after = copy.deepcopy(before)
    node = before["collections"]["example"]["nodeids"][0]
    before["collections"]["example"]["parameters"] = {node: {"dtype": "bf16"}}
    after["collections"]["example"]["parameters"] = {node: {"dtype": "fp32"}}
    before, after = refreeze(before), refreeze(after)
    coverage = reuse.compare_coverage(before, after)
    assert coverage["parameter_changes"][node] == {
        "previous": {"dtype": "bf16"},
        "current": {"dtype": "fp32"},
    }
    assert coverage["removed"] == []
    assert reuse.evaluate_gate(after, report(after))["allowed"]

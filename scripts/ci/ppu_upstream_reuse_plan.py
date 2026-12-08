# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

TARGETS = ("cpu", "890p", "810e")
STATUSES = ("passed", "failed", "coverage_changed", "unclassified", "not_run")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _normalize(value):
    if isinstance(value, dict):
        _require(all(isinstance(k, str) for k in value), "non-string JSON key")
        return {k: _normalize(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize(v) for v in value]
    _require(value is None or type(value) in (str, bool, int, float), "non-JSON value")
    return value


def _canonical(value) -> bytes:
    return json.dumps(
        _normalize(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: dict, field: str | None = None) -> str:
    data = {k: v for k, v in value.items() if k != field}
    return hashlib.sha256(_canonical(data)).hexdigest()


def _hash(value, length: int = 64) -> bool:
    pattern = rf"[0-9a-fA-F]{{{length}}}"
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _schema(value, label: str) -> None:
    _require(isinstance(value, dict), f"{label} must be an object")
    schema = value.get("schema")
    _require(type(schema) is int and schema == 1, f"invalid {label} schema")


def _text(value, label: str, *, empty: bool = False) -> None:
    valid = isinstance(value, str) and (empty or bool(value.strip()))
    _require(valid, f"invalid {label}")
    _require(not any(ord(c) < 32 or ord(c) == 127 for c in value), f"invalid {label}")


def _strings(value, label: str) -> None:
    _require(isinstance(value, list), f"{label} must be a list")
    _require(all(isinstance(item, str) for item in value), f"invalid {label} string")


def _path(value, *, fixture: bool = False) -> None:
    _text(value, "test path")
    parts = value.split("/")
    bounded = parts[0] == "tests" and len(parts) > 1
    bounded |= fixture and value == "conftest.py"
    _require(
        bounded and "\\" not in value and not {"", ".", ".."}.intersection(parts),
        f"path must remain under tests/: {value!r}",
    )
    name = parts[-1]
    if fixture:
        _require(name == "conftest.py", "invalid conftest path")
    else:
        matches = name.startswith("test_") or name.endswith("_test.py")
        _require(name.endswith(".py") and matches, "invalid test filename")


def _nodes(value, label: str, path: str | None = None) -> None:
    _strings(value, label)
    _require(len(set(value)) == len(value), f"duplicate nodeid in {label}")
    for node in value:
        _text(node, label)
        file, sep, case = node.partition("::")
        _path(file)
        _require(bool(sep and case.strip()), f"invalid nodeid: {node!r}")
        _require(path is None or file == path, f"nodeid outside entry: {node!r}")


def _open_directory(path: Path) -> int:
    _require(".." not in path.parts, "parent traversal is not allowed")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.absolute().parts[1:]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read_at(fd: int, name: str) -> bytes:
    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    with os.fdopen(child, "rb") as stream:
        regular = stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
        _require(regular, f"not a regular file: {name}")
        return stream.read()


def inventory(root: Path) -> dict:
    hashes, fixtures = {}, {}
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def walk(fd: int, prefix: str) -> None:
        with os.scandir(fd) as listing:
            names = sorted(item.name for item in listing)
        for name in names:
            path = f"{prefix}/{name}"
            mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            _require(not stat.S_ISLNK(mode), f"symlink in test tree: {path}")
            if stat.S_ISDIR(mode):
                child = os.open(name, flags, dir_fd=fd)
                try:
                    walk(child, path)
                finally:
                    os.close(child)
            elif (
                name == "conftest.py"
                or name.endswith(".py")
                and (name.startswith("test_") or name.endswith("_test.py"))
            ):
                _path(path, fixture=name == "conftest.py")
                digest = hashlib.sha256(_read_at(fd, name)).hexdigest()
                (fixtures if name == "conftest.py" else hashes)[path] = digest

    root_fd = _open_directory(root)
    try:
        try:
            data = _read_at(root_fd, "conftest.py")
            fixtures["conftest.py"] = hashlib.sha256(data).hexdigest()
        except FileNotFoundError:
            pass
        fd = os.open("tests", flags, dir_fd=root_fd)
        try:
            walk(fd, "tests")
        finally:
            os.close(fd)
    finally:
        os.close(root_fd)
    files = {}
    for path, digest in sorted(hashes.items()):
        parents = PurePosixPath(path).parents
        context = {
            name: value
            for name, value in sorted(fixtures.items())
            if PurePosixPath(name).parent in parents
        }
        files[path] = {"sha256": digest, "conftest": context}
    return {"schema": 1, "files": files}


def _identity(value) -> None:
    _require(isinstance(value, dict), "identity must be an object")
    for key in ("upstream_sha", "sail_sha"):
        _require(_hash(value.get(key), 40), f"identity {key} must be 40hex")
    if "tested_sail_sha" in value:
        _require(_hash(value["tested_sail_sha"], 40), "invalid tested SAIL SHA")
    _require(value.get("target") in TARGETS, "invalid identity target")
    _require(value.get("mode") in ("regression", "candidate"), "invalid identity mode")
    if "environment" in value:
        _require(isinstance(value["environment"], dict), "invalid environment object")


def _snapshot(value) -> None:
    _schema(value, "inventory")
    _require(isinstance(value.get("files"), dict), "invalid inventory files")
    fixtures = {}
    for path, row in value["files"].items():
        _path(path)
        _require(
            isinstance(row, dict) and _hash(row.get("sha256")), "invalid file hash"
        )
        _require(isinstance(row.get("conftest"), dict), "invalid conftest object")
        for name, digest in row["conftest"].items():
            _path(name, fixture=True)
            ancestor = PurePosixPath(name).parent in PurePosixPath(path).parents
            _require(ancestor and _hash(digest), "invalid ancestor conftest/hash")
            _require(name not in fixtures or fixtures[name] == digest, "conftest drift")
            fixtures[name] = digest


def _entries(value) -> dict:
    _require(isinstance(value, list), "entries must be a list")
    rows, seen_nodes = {}, set()
    for row in value:
        _require(isinstance(row, dict), "entry must be an object")
        key = row.get("id")
        valid = isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_-]+", key)
        _require(bool(valid), "invalid entry id")
        _require(key not in rows, f"duplicate entry id: {key}")
        rows[key] = row
        _path(row.get("path"))
        minimum = row.get("min_tests")
        _require(type(minimum) is int and minimum >= 1, "min_tests must be positive")
        if "mode" in row:
            _require(row["mode"] in ("direct", "adapted"), "invalid entry mode")
        if row.get("mode") == "direct":
            _require(
                not any(
                    row.get(name)
                    for name in ("nodeids", "markers", "keywords", "deselect", "xfail")
                ),
                "direct entries must not narrow or excuse upstream tests",
            )
        if "chips" in row:
            chips = row["chips"]
            _strings(chips, "chips")
            valid = chips and len(set(chips)) == len(chips)
            _require(bool(valid) and all(c in TARGETS for c in chips), "invalid chips")
        for field in ("markers", "keywords", "category", "reason", "skip_reason"):
            if field in row:
                _text(row[field], field, empty=True)
        for field in ("nodeids", "deselect"):
            if field in row:
                _nodes(row[field], field, row["path"])
        nodes = set(row.get("nodeids", []))
        _require(not seen_nodes & nodes, "duplicate nodeid across entries")
        seen_nodes.update(nodes)
        if "env" in row:
            _require(isinstance(row["env"], dict), "env must be an object")
            for name, item in row["env"].items():
                _require(bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)), "env key")
                _require(isinstance(item, str) and "\x00" not in item, "env value")
        for field in ("xfail", "hub_repos", "config_fixtures"):
            if field not in row or field == "hub_repos" and row[field] is None:
                continue
            _strings(row[field], field)
            if field != "xfail":
                pattern = r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*"
                _require(all(re.fullmatch(pattern, r) for r in row[field]), field)
        if "allowed_skips" in row:
            _require(isinstance(row["allowed_skips"], list), "invalid allowed_skips")
            for rule in row["allowed_skips"]:
                fields = {"nodeid", "reason", "max_count"}
                _require(isinstance(rule, dict) and set(rule) == fields, "skip rule")
                _text(rule["nodeid"], "skip nodeid")
                _text(rule["reason"], "skip reason")
                count = rule["max_count"]
                _require(type(count) is int and count >= 1, "invalid skip max_count")
    return rows


def _plan_data(plan: dict) -> None:
    _schema(plan, "plan")
    _require(plan.get("kind") == "plan", "invalid plan kind")
    _identity(plan.get("identity"))
    _snapshot(plan.get("inventory"))
    rows = _entries(plan.get("entries"))
    collections = plan.get("collections")
    _require(isinstance(collections, dict), "collections must be an object")
    _require(set(collections) <= set(rows), "unknown collection entry")
    seen = set()
    for key, row in collections.items():
        _require(isinstance(row, dict), "collection must be an object")
        _require(type(row.get("returncode")) is int, "invalid collection returncode")
        _strings(row.get("errors"), "collection errors")
        _nodes(row.get("nodeids"), "collection nodeids", rows[key]["path"])
        _require(not seen & set(row["nodeids"]), "duplicate collection nodeid")
        if "parameters" in row:
            parameters = row["parameters"]
            _require(isinstance(parameters, dict), "invalid collection parameters")
            _require(
                set(parameters) <= set(row["nodeids"]), "parameters outside collection"
            )
        seen.update(row["nodeids"])


def make_plan(
    identity: dict, entries: list[dict], snapshot: dict, collections: dict
) -> dict:
    plan = dict(
        schema=1,
        kind="plan",
        identity=identity,
        entries=entries,
        inventory=snapshot,
        collections=collections,
    )
    plan = _normalize(plan)
    _plan_data(plan)
    plan["plan_id"] = _digest(plan)
    return plan


def validate_plan(plan: dict) -> None:
    _plan_data(plan)
    _require(plan.get("plan_id") == _digest(plan, "plan_id"), "plan digest mismatch")


def _junit_node(node: str) -> str:
    path, _, item = node.partition("::")
    selector, bracket, parameters = item.partition("[")
    classes, _, name = selector.rpartition("::")
    classname = path.removesuffix(".py").replace("/", ".")
    if classes:
        classname += "." + classes.replace("::", ".")
    return f"{classname}::{name}{bracket}{parameters}"


def _outcomes(entry: dict, result: dict) -> None:
    outcomes = result.get("outcomes")
    _require(isinstance(outcomes, dict), "missing per-node outcomes")
    _require(set(outcomes) == set(result["nodeids"]), "incomplete per-node outcomes")
    valid = {"passed", "failed", "error", "skipped"}
    _require(all(value in valid for value in outcomes.values()), "invalid node outcome")
    counts = Counter(outcomes.values())
    for outcome, field in (
        ("passed", "passed"),
        ("failed", "failures"),
        ("error", "errors"),
        ("skipped", "skipped"),
    ):
        _require(
            counts[outcome] == result[field], "outcomes contradict execution counts"
        )
    skipped = {node for node, outcome in outcomes.items() if outcome == "skipped"}
    details = result.get("skip_details", {})
    _require(
        isinstance(details, dict) and set(details) == skipped, "missing skip evidence"
    )
    rules = entry.get("allowed_skips", [])
    used = Counter()
    for node, outcome in outcomes.items():
        legacy = _junit_node(node)
        expected = any(pattern in legacy for pattern in entry.get("xfail", []))
        if outcome == "failed":
            _require(expected, f"unreviewed failure: {node}")
        if outcome != "skipped":
            continue
        detail = details[node]
        _require(isinstance(detail, dict), "invalid skip evidence")
        reason, kind = detail.get("reason"), detail.get("type")
        _require(isinstance(reason, str) and bool(reason), "missing skip reason")
        _require(kind in {"pytest.skip", "pytest.xfail"}, "invalid skip type")
        if kind == "pytest.xfail" and expected:
            continue
        matches = [
            index
            for index, rule in enumerate(rules)
            if fnmatchcase(legacy, rule["nodeid"]) and rule["reason"] in reason
        ]
        _require(len(matches) == 1, f"undeclared or ambiguous skip: {node}")
        index = matches[0]
        used[index] += 1
        _require(used[index] <= rules[index]["max_count"], "skip bound exceeded")


def evaluate_gate(plan: dict, report: dict) -> dict:
    reasons = []
    try:
        validate_plan(plan)
        _canonical(report)
        _schema(report, "report")
        _identity(report.get("identity"))
        _require(isinstance(report.get("entries"), dict), "invalid report entries")
    except (ValueError, TypeError, KeyError, RecursionError, UnicodeError) as exc:
        return {"allowed": False, "reasons": [f"invalid plan/report: {exc}"]}
    if report.get("plan_id") != plan["plan_id"]:
        reasons.append("report plan_id mismatch")
    if _canonical(report["identity"]) != _canonical(plan["identity"]):
        reasons.append("report identity mismatch")
    rows = {row["id"]: row for row in plan["entries"]}
    if not rows:
        reasons.append("plan has no required entries")
    missing = set(rows) - set(report["entries"])
    extra = set(report["entries"]) - set(rows)
    if missing:
        reasons.append(f"missing report entries: {sorted(missing)}")
    if extra:
        reasons.append(f"extra report entries: {sorted(extra)}")
    for key, entry in rows.items():
        collection = plan["collections"].get(key)
        success = collection and collection["returncode"] == 0
        if not success or collection["errors"] or not collection["nodeids"]:
            reasons.append(f"{key}: collection missing, empty or unsuccessful")
        elif len(collection["nodeids"]) < entry["min_tests"]:
            reasons.append(f"{key}: collection below min_tests")
        if entry["path"] not in plan["inventory"]["files"]:
            reasons.append(f"{key}: source absent from inventory (coverage changed)")
        if "chips" in entry and plan["identity"]["target"] not in entry["chips"]:
            reasons.append(f"{key}: entry is not applicable to target")
        if key not in report["entries"]:
            continue
        result = report["entries"][key]
        try:
            _require(isinstance(result, dict), "entry result must be an object")
            _require(result.get("status") in STATUSES, "invalid status")
            _require(type(result.get("verified")) is bool, "verified must be boolean")
            _require(type(result.get("returncode")) is int, "invalid returncode")
            for count in ("passed", "collected", "failures", "errors", "skipped"):
                number = result.get(count)
                _require(type(number) is int and number >= 0, f"invalid {count} count")
            _nodes(result.get("nodeids"), "execution nodeids", entry["path"])
            _outcomes(entry, result)
        except (ValueError, TypeError, KeyError) as exc:
            reasons.append(f"{key}: invalid execution result: {exc}")
            continue
        if result["status"] != "passed" or result["verified"] is not True:
            reasons.append(f"{key}: execution is not verified passed")
        total = sum(result[c] for c in ("passed", "failures", "errors", "skipped"))
        if result["collected"] != total or total != len(result["nodeids"]):
            reasons.append(f"{key}: inconsistent execution counts")
        if result["passed"] < 1 or result["collected"] < entry["min_tests"]:
            reasons.append(f"{key}: insufficient actual passing coverage")
        if collection and result["nodeids"] != collection["nodeids"]:
            reasons.append(f"{key}: node mismatch (coverage changed)")
        expected_failure = bool(entry.get("xfail")) and result["failures"] > 0
        expected_code = 1 if result["failures"] else 0
        invalid = result["errors"] or result["returncode"] != expected_code
        if invalid or result["failures"] and not expected_failure:
            reasons.append(f"{key}: unsuccessful execution or unreviewed failures")
    return {"allowed": not reasons, "reasons": reasons}


def compare_coverage(previous_plan: dict, current_plan: dict) -> dict:
    validate_plan(previous_plan)
    validate_plan(current_plan)

    def collected(plan):
        return {
            node
            for row in plan["collections"].values()
            if row["returncode"] == 0 and not row["errors"]
            for node in row["nodeids"]
        }

    previous_nodes, current_nodes = collected(previous_plan), collected(current_plan)

    def parameters(plan):
        return {
            node: value
            for row in plan["collections"].values()
            for node, value in row.get("parameters", {}).items()
        }

    old_parameters, new_parameters = parameters(previous_plan), parameters(current_plan)
    parameter_changes = {
        node: {"previous": old_parameters[node], "current": new_parameters[node]}
        for node in sorted(set(old_parameters) & set(new_parameters))
        if old_parameters[node] != new_parameters[node]
    }
    before = previous_plan["inventory"]["files"]
    after = current_plan["inventory"]["files"]
    added_files = sorted(set(after) - set(before))
    removed_files = sorted(set(before) - set(after))
    renames = []
    for old in removed_files:
        digest = before[old]["sha256"]
        old_matches = [p for p in before if before[p]["sha256"] == digest]
        new_matches = [p for p in after if after[p]["sha256"] == digest]
        if len(old_matches) == len(new_matches) == 1 and new_matches[0] in added_files:
            renames.append(
                {"previous": old, "current": new_matches[0], "sha256": digest}
            )
    pairs = [(p, p) for p in sorted(set(before) & set(after))]
    pairs += [(row["previous"], row["current"]) for row in renames]
    fixtures = {}
    for old, new in pairs:
        if before[old]["conftest"] != after[new]["conftest"]:
            fixtures[new] = {
                "previous_path": old,
                "previous": before[old]["conftest"],
                "current": after[new]["conftest"],
            }
    changed = [
        p
        for p in sorted(set(before) & set(after))
        if before[p]["sha256"] != after[p]["sha256"]
    ]
    result = {
        "schema": 1,
        "kind": "coverage",
        "previous_plan_id": previous_plan["plan_id"],
        "plan_id": current_plan["plan_id"],
        "added": sorted(current_nodes - previous_nodes),
        "removed": sorted(previous_nodes - current_nodes),
        "added_files": added_files,
        "removed_files": removed_files,
        "renames": renames,
        "changed_files": changed,
        "conftest_changes": fixtures,
        "parameter_changes": parameter_changes,
    }
    return _normalize(result)


def validate_baseline(value: dict) -> None:
    _schema(value, "baseline")
    _require(value.get("kind") == "baseline", "invalid baseline kind")
    _text(value.get("reviewer"), "reviewer")
    _require(type(value.get("approve_coverage")) is bool, "invalid coverage approval")
    previous_id = value.get("previous_baseline_id")
    _require(previous_id is None or _hash(previous_id), "invalid previous baseline id")
    validate_plan(value.get("plan"))
    coverage = value.get("coverage")
    if previous_id is None:
        _require(coverage is None, "initial baseline must not claim prior coverage")
    else:
        _schema(coverage, "coverage")
        _require(coverage.get("kind") == "coverage", "invalid coverage kind")
        _require(
            coverage.get("plan_id") == value["plan"]["plan_id"],
            "coverage plan mismatch",
        )
        _require(_hash(coverage.get("previous_plan_id")), "invalid previous plan id")
        _nodes(coverage.get("added"), "added coverage nodes")
        _nodes(coverage.get("removed"), "removed coverage nodes")
        added, removed = set(coverage["added"]), set(coverage["removed"])
        current = {
            node
            for row in value["plan"]["collections"].values()
            for node in row["nodeids"]
        }
        _require(
            added <= current and not removed & current, "inconsistent coverage nodes"
        )
        _require(
            not removed or value["approve_coverage"],
            "removed coverage lacks explicit approval",
        )
    matches = value.get("baseline_id") == _digest(value, "baseline_id")
    _require(matches, "baseline digest mismatch")
    report = value.get("report")
    _require(isinstance(report, dict), "previous baseline has no report")
    matches = value.get("report_sha256") == _digest(report)
    _require(matches, "baseline report digest mismatch")
    gate = evaluate_gate(value["plan"], report)
    _require(gate["allowed"], f"previous baseline gate rejected: {gate['reasons']}")


def promote_baseline(
    plan: dict,
    report: dict,
    *,
    reviewer: str,
    previous: dict | None = None,
    approve_coverage: bool = False,
) -> dict:
    _text(reviewer, "reviewer")
    _require(type(approve_coverage) is bool, "approve_coverage must be boolean")
    gate = evaluate_gate(plan, report)
    _require(gate["allowed"], f"gate rejected promotion: {gate['reasons']}")
    coverage = None
    previous_id = None
    if previous is not None:
        validate_baseline(previous)
        previous_id = previous["baseline_id"]
        target = previous["plan"]["identity"]["target"]
        _require(target == plan["identity"]["target"], "baseline target mismatch")
        coverage = compare_coverage(previous["plan"], plan)
        _require(
            not coverage["removed"] or approve_coverage,
            "removed/renamed nodes require approve_coverage",
        )
    baseline = dict(
        schema=1,
        kind="baseline",
        plan=plan,
        report=report,
        report_sha256=_digest(report),
        reviewer=reviewer,
        previous_baseline_id=previous_id,
        approve_coverage=approve_coverage,
        coverage=coverage,
    )
    baseline = _normalize(baseline)
    baseline["baseline_id"] = _digest(baseline)
    return baseline


def _object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def read_bytes(path: str) -> bytes:
    file = Path(path)
    fd = _open_directory(file.parent)
    try:
        return _read_at(fd, file.name)
    finally:
        os.close(fd)


def _load(path: str) -> dict:
    return json.loads(read_bytes(path), object_pairs_hook=_object)


def _write_exclusive(path: str, value: dict) -> None:
    content = _canonical(value) + b"\n"
    file = Path(path)
    _require(file.name not in ("", ".", ".."), "invalid output path")
    fd = _open_directory(file.parent)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        child = os.open(file.name, flags, 0o644, dir_fd=fd)
        with os.fdopen(child, "wb") as stream:
            stream.write(content)
    finally:
        os.close(fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("inventory", allow_abbrev=False)
    discover.add_argument("--root", required=True)
    compare = commands.add_parser("compare", allow_abbrev=False)
    compare.add_argument("--previous-plan", required=True)
    compare.add_argument("--plan", required=True)
    promote = commands.add_parser("promote", allow_abbrev=False)
    promote.add_argument("--plan", required=True)
    promote.add_argument("--report", required=True)
    promote.add_argument("--reviewer", required=True)
    promote.add_argument("--previous-baseline")
    promote.add_argument("--approve-coverage", action="store_true")
    for command in (discover, compare, promote):
        command.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory":
            result = inventory(Path(args.root))
        elif args.command == "compare":
            result = compare_coverage(_load(args.previous_plan), _load(args.plan))
        else:
            previous = _load(args.previous_baseline) if args.previous_baseline else None
            result = promote_baseline(
                _load(args.plan),
                _load(args.report),
                reviewer=args.reviewer,
                previous=previous,
                approve_coverage=args.approve_coverage,
            )
        _write_exclusive(args.output, result)
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        RecursionError,
        UnicodeError,
    ) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

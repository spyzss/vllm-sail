# SPDX-License-Identifier: Apache-2.0
"""Collect upstream definitions and parameter variants qualified offline."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

MANIFEST = Path(__file__).with_name("partial_files.json")
# None selects the whole definition. A set selects exact pytest node IDs.
NodeSelection = dict[str, frozenset[str] | None]
NODES = pytest.StashKey[NodeSelection]()
PATHS = pytest.StashKey[frozenset[Path]]()


def read_nodes(manifest: Path, pin: str) -> NodeSelection:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["upstream_sha"] != pin or not pin:
        raise ValueError("Partial-test manifest does not match EXPECTED_VLLM_COMMIT")
    nodes: NodeSelection = {}
    for module, names in data["modules"].items():
        path = Path(module)
        if (
            path.parts[:1] != ("tests",)
            or path.as_posix() != module
            or ".." in path.parts
            or path.suffix != ".py"
            or not names
            or names != sorted(set(names))
        ):
            raise ValueError(f"Invalid partial-test entry: {module}")
        for name in names:
            if not all(part.isidentifier() for part in name.split("::")):
                raise ValueError(f"Expected an exact test definition: {module}::{name}")
            nodes[f"{module}::{name}"] = None
    if not nodes:
        raise ValueError("Empty partial-test manifest")

    parameter_ids = data.get("parameter_ids", {})
    if not isinstance(parameter_ids, dict):
        raise ValueError("Expected a mapping of definitions to parameter IDs")
    for definition, ids in parameter_ids.items():
        if (
            definition not in nodes
            or not isinstance(ids, list)
            or not ids
            or any(not isinstance(value, str) for value in ids)
            or ids != sorted(set(ids))
        ):
            raise ValueError(f"Invalid parameter IDs for {definition}")
        nodes[definition] = frozenset(f"{definition}[{value}]" for value in ids)
    return nodes


def includes_node(nodes: NodeSelection, nodeid: str) -> bool:
    definition = nodeid.partition("[")[0]
    if definition not in nodes:
        return False
    variants = nodes[definition]
    return variants is None or nodeid in variants


def pytest_addoption(parser):
    parser.addoption(
        "--sail-partial-manifest",
        type=Path,
        default=MANIFEST,
        help="Pinned upstream test definitions and optional exact parameter IDs",
    )


def pytest_configure(config):
    try:
        nodes = read_nodes(
            config.getoption("--sail-partial-manifest"),
            os.environ.get("EXPECTED_VLLM_COMMIT", ""),
        )
    except (OSError, ValueError, KeyError) as error:
        raise pytest.UsageError(str(error)) from error
    config.stash[NODES] = nodes
    modules = {config.rootpath / node.partition("::")[0] for node in nodes}
    config.stash[PATHS] = frozenset(
        modules | {parent for module in modules for parent in module.parents}
    )


def pytest_ignore_collect(collection_path, config):
    if collection_path not in config.stash[PATHS]:
        return True
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makeitem(collector, name, obj):
    # pytest_generate_tests for an excluded function can need assets of its own.
    if name.startswith("test") and callable(obj):
        if f"{collector.nodeid}::{name}" not in collector.config.stash[NODES]:
            return []  # pytest skips the object before calling its parametrization hook
    return None


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    # Prune parameter variants before pytest visits them or reports collection.
    report = yield
    if report.passed:
        nodes = collector.config.stash[NODES]
        report.result[:] = [
            child
            for child in report.result
            if not isinstance(child, pytest.Item) or includes_node(nodes, child.nodeid)
        ]
    return report


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    # Other collection hooks can insert items into the final list.
    nodes = config.stash[NODES]
    keep, drop = [], []
    for item in items:
        (keep if includes_node(nodes, item.nodeid) else drop).append(item)
    items[:] = keep
    if drop:
        config.hook.pytest_deselected(items=drop)

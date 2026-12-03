# SPDX-License-Identifier: Apache-2.0
"""Select audited definitions from mixed upstream modules before parametrization."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

MANIFEST = Path(__file__).with_name("manifest.json")
NODES = pytest.StashKey[frozenset[str]]()
PATHS = pytest.StashKey[frozenset[Path]]()


def read_nodes(manifest: Path, pin: str) -> frozenset[str]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["upstream_sha"] != pin or not pin:
        raise ValueError("Partial-test manifest does not match EXPECTED_VLLM_COMMIT")
    nodes = set()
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
            nodes.add(f"{module}::{name}")
    if not nodes:
        raise ValueError("Empty partial-test manifest")
    return frozenset(nodes)


def pytest_addoption(parser):
    parser.addoption(
        "--sail-partial-manifest",
        type=Path,
        default=MANIFEST,
        help="Pinned upstream modules and exact test definitions to collect",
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


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # Check final IDs too, including items returned by third-party collectors.
    keep, drop = [], []
    for item in items:
        definition = item.nodeid.partition("[")[0]
        (keep if definition in config.stash[NODES] else drop).append(item)
    items[:] = keep
    if drop:
        config.hook.pytest_deselected(items=drop)

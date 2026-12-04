# SPDX-License-Identifier: Apache-2.0
"""Record upstream pytest outcomes even when a later test times out."""

import json
import os
import sys
from pathlib import Path

import pytest


def record(event, **details):
    with Path(os.environ["REUSE_EVENTS"]).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": event, **details}) + "\n")


def pytest_collection_finish(session):
    record("collected", nodes=[item.nodeid for item in session.items])


def pytest_deselected(items):
    record("deselected", nodes=[item.nodeid for item in items])


def pytest_collectreport(report):
    if report.failed or report.skipped:
        record(
            "collection_issue",
            node=report.nodeid,
            outcome=report.outcome,
            reason=str(report.longrepr),
        )


def pytest_runtest_logstart(nodeid, location):
    record("started", node=nodeid)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # Upstream's fork_new_process_for_each_test translates a child skip to
    # os._exit(0). Keep its control flow and record the skip before that exit.
    parent = os.getpid()
    original_exit = os._exit

    def observed_exit(code):
        error = sys.exc_info()[1]
        if (
            code == 0
            and os.getpid() != parent
            and isinstance(error, pytest.skip.Exception)
        ):
            record("fork_skip", node=item.nodeid, reason=str(error))
        original_exit(code)

    os._exit = observed_exit
    try:
        return (yield)
    finally:
        os._exit = original_exit


def pytest_runtest_logreport(report):
    record(
        "phase",
        node=report.nodeid,
        phase=report.when,
        outcome=report.outcome,
        xfail=getattr(report, "wasxfail", None),
        reason=str(report.longrepr) if not report.passed else "",
    )

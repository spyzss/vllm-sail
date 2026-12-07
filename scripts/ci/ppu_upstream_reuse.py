# SPDX-License-Identifier: Apache-2.0
"""Run the upstream Prefix Cache suite from an isolated tests-only checkout."""

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

import pytest

SUITE = Path("tests/v1/core/prefix_cache")


def ignore_args(blacklist: Path) -> list[str]:
    if blacklist.resolve() != blacklist.absolute():
        raise ValueError(f"Blacklist must be a regular file: {blacklist}")
    entries = json.loads(blacklist.read_text(encoding="utf-8"))
    if not isinstance(entries, dict):
        raise ValueError("Blacklist must map file paths to reasons and evidence")

    args: list[str] = []
    for name, entry in sorted(entries.items()):
        path = PurePosixPath(name)
        if (
            not path.is_relative_to(SUITE)
            or path.as_posix() != name
            or ".." in path.parts
            or path.suffix != ".py"
        ):
            raise ValueError(
                f"Blacklist path must name a Python file in {SUITE}: {name}"
            )
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip()
            for key in ("reason", "evidence")
        ):
            raise ValueError(f"Blacklist entry needs a reason and evidence: {name}")
        if Path(path).is_file():
            print(
                f"Excluded upstream test {name}: {entry['reason']} ({entry['evidence']})"
            )
            args.extend(("--ignore", name))
        else:
            print(f"Upstream blacklist path absent: {name}")
    return args


class RequirePassingTest:
    def __init__(self) -> None:
        self.passed = False

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" and report.passed and not hasattr(report, "wasxfail"):
            self.passed = True

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus == pytest.ExitCode.OK and not self.passed:
            print("Upstream reuse did not pass any tests", flush=True)
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blacklist", type=Path, required=True)
    parser.add_argument("--junit-xml", type=Path, required=True)
    args = parser.parse_args()
    if not SUITE.is_dir():
        parser.error(f"Missing upstream test directory: {SUITE}")
    try:
        ignores = ignore_args(args.blacklist)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sys.path.insert(0, str(Path.cwd()))
    return pytest.main(
        [
            str(SUITE),
            *ignores,
            "-q",
            "-ra",
            "-p",
            "no:cacheprovider",
            "--continue-on-collection-errors",
            "-o",
            "junit_family=xunit1",
            f"--junitxml={args.junit_xml}",
        ],
        plugins=[RequirePassingTest()],
    )


if __name__ == "__main__":
    raise SystemExit(main())

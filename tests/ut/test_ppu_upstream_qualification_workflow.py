# SPDX-License-Identifier: Apache-2.0
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
SHA = "a" * 40


def workflow(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())


@pytest.fixture(scope="module")
def reuse_job():
    return workflow("_ppu-upstream-reuse.yaml")["jobs"]["upstream-reuse"]


def test_qualification_dispatch_requires_exact_source_wheels_and_explicit_scopes():
    config = workflow("ppu-upstream-qualification.yaml")
    assert set(config[True]) == {"workflow_dispatch"}
    inputs = config[True]["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "tested_sail_sha",
        "wheel_source_sha",
        "build_run_id",
        "scopes",
    }
    assert all(
        value["type"] == "string" and value["required"] for value in inputs.values()
    )
    assert all("default" not in value for value in inputs.values())
    assert config["permissions"] == {"contents": "read", "actions": "read"}
    assert config["cache-mode"] == "none"
    assert set(config["jobs"]) == {"qualification"}
    job = config["jobs"]["qualification"]
    assert job["permissions"] == config["permissions"]
    assert job["uses"] == "./.github/workflows/_ppu-upstream-reuse.yaml"
    assert job["with"] == {
        "pr_head_sha": "${{ inputs.tested_sail_sha }}",
        "wheel_source_sha": "${{ inputs.wheel_source_sha }}",
        "build_run_id": "${{ inputs.build_run_id }}",
        "pr_mode": False,
        "reuse_mode": "candidate",
        "reuse_scopes": "${{ inputs.scopes }}",
    }
    assert "if" not in job and "continue-on-error" not in job and "secrets" not in job


def run_validation(job, tmp_path, **inputs):
    step = next(step for step in job["steps"] if step.get("id") == "reuse-inputs")
    assert "${{" not in step["run"]
    output = tmp_path / "output"
    result = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            step["run"].replace("python3", shlex.quote(sys.executable), 1),
        ],
        env={
            **os.environ,
            "REUSE_MODE": "candidate",
            "REUSE_SCOPES": "tests/v1/core",
            "TESTED_SAIL_SHA": SHA,
            "WHEEL_SOURCE_SHA": SHA,
            "BUILD_RUN_ID": "123",
            **inputs,
            "GITHUB_OUTPUT": str(output),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert not (tmp_path / "injected").exists()
    return result, output.read_text() if output.exists() else ""


@pytest.mark.parametrize(
    "mode,scopes",
    [
        ("regression", ""),
        ("candidate", "tests/v1/core"),
        ("candidate", "tests/v1/core,tests/entrypoints/openai"),
    ],
)
def test_valid_reuse_inputs_are_passed_losslessly(reuse_job, tmp_path, mode, scopes):
    result, output = run_validation(
        reuse_job, tmp_path, REUSE_MODE=mode, REUSE_SCOPES=scopes
    )
    assert result.returncode == 0, result.stderr
    assert output == f"mode={mode}\nscopes={scopes}\n"


@pytest.mark.parametrize(
    "mode,scopes",
    [
        ("", ""),
        ("full", ""),
        ("candidate; touch injected", "tests/v1/core"),
        ("regression", "tests/v1/core"),
        ("regression", " "),
        ("candidate", ""),
        ("candidate", "/tests/v1/core"),
        ("candidate", "tests"),
        ("candidate", "tests/../core"),
        ("candidate", "tests/core..old"),
        ("candidate", "tests//core"),
        ("candidate", "tests/core/"),
        ("candidate", "tests/core,"),
        ("candidate", ",tests/core"),
        ("candidate", "tests/core,,tests/v1"),
        ("candidate", "tests/core::test_case"),
        ("candidate", "tests/$(touch injected)"),
        ("candidate", "tests/`touch injected`"),
        ("candidate", "tests/core;touch injected"),
        ("candidate", "tests/core\nscopes=tests/other"),
        ("candidate", "tests/core, tests/v1"),
        ("candidate", "tests/core\\other"),
        ("candidate", "other/tests/core"),
    ],
)
def test_unsafe_modes_or_scopes_fail_before_scheduling(
    reuse_job, tmp_path, mode, scopes
):
    result, output = run_validation(
        reuse_job, tmp_path, REUSE_MODE=mode, REUSE_SCOPES=scopes
    )
    assert result.returncode != 0
    assert not output


@pytest.mark.parametrize(
    "inputs",
    [
        {"TESTED_SAIL_SHA": "main"},
        {"TESTED_SAIL_SHA": "a" * 39},
        {"TESTED_SAIL_SHA": "a" * 41},
        {"TESTED_SAIL_SHA": ""},
        {"WHEEL_SOURCE_SHA": "main"},
        {"WHEEL_SOURCE_SHA": ""},
        {"WHEEL_SOURCE_SHA": "b" * 40},
        {"BUILD_RUN_ID": ""},
        {"BUILD_RUN_ID": "0"},
        {"BUILD_RUN_ID": "123;touch injected"},
    ],
)
def test_candidate_rejects_mutable_or_mismatched_source_and_invalid_build(
    reuse_job, tmp_path, inputs
):
    result, output = run_validation(reuse_job, tmp_path, **inputs)
    assert result.returncode != 0
    assert not output


def test_validated_mode_and_scopes_use_pod_environment_not_shell_interpolation(
    reuse_job,
):
    steps = reuse_job["steps"]
    validation = next(step for step in steps if step.get("id") == "reuse-inputs")
    checkout = next(step for step in steps if step.get("name") == "Check out vLLM SAIL")
    assert steps.index(validation) < steps.index(checkout)
    assert validation["env"]["TESTED_SAIL_SHA"] == "${{ inputs.pr_head_sha }}"
    assert validation["env"]["WHEEL_SOURCE_SHA"] == "${{ inputs.wheel_source_sha }}"
    cluster = next(step for step in steps if step.get("id") == "cluster")
    assert (
        cluster["uses"]
        == "t-head/ci-infra/cluster-run@3661b2f715e378431ea06f2124fb0e78b4c1c20b"
    )
    assert (
        cluster["env"]["PPU_CI_REUSE_MODE"] == "${{ steps.reuse-inputs.outputs.mode }}"
    )
    assert (
        cluster["env"]["PPU_CI_REUSE_SCOPES"]
        == "${{ steps.reuse-inputs.outputs.scopes }}"
    )
    assert "${{" not in cluster["with"]["command"]
    assert "extra_env" not in cluster["with"]
    assert "continue-on-error" not in cluster
    pin = next(step for step in steps if step.get("id") == "upstream")
    assert pin["env"] == {"SOURCE_DIR": "${{ steps.runtime.outputs.source }}"}
    assert "vllm-main-verified.commit" in pin["run"]
    assert "^[0-9a-f]{40}$" in pin["run"]
    assert "inputs." not in pin["run"]
    assert (
        cluster["env"]["PPU_CI_EXPECTED_VLLM_COMMIT"]
        == "${{ steps.upstream.outputs.ref }}"
    )
    assert "PPU_CI_CANDIDATE_UPSTREAM_COMMIT" not in cluster["env"]


def test_default_pr_pipeline_keeps_regression_mode_and_existing_source_contract():
    inputs = workflow("_ppu-upstream-reuse.yaml")[True]["workflow_call"]["inputs"]
    assert inputs["reuse_mode"] == {"type": "string", "default": "regression"}
    assert inputs["reuse_scopes"]["type"] == "string"
    assert inputs["reuse_scopes"]["default"] == ""
    job = workflow("ppu-build-and-test.yaml")["jobs"]["upstream-reuse"]
    assert job["with"]["pr_mode"] is True
    assert job["with"]["pr_head_sha"] == "${{ inputs.pr_head_sha || github.sha }}"
    assert "reuse_mode" not in job["with"] and "reuse_scopes" not in job["with"]

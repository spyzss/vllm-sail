# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CI_DIR = ROOT / "scripts/ci"
POLICY = ROOT / "tests/ppu/policy/models/deepseek-v4.1-flash.yaml"
INT8_POLICY = POLICY.with_stem("deepseek-v4.1-flash-810e")
BASELINE = ROOT / "tests/e2e/perf/baselines/890p/deepseek-v4.1-flash-light-perf.json"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(CI_DIR))
    monkeypatch.syspath_prepend(str(ROOT / "tests/e2e/perf"))
    import ppu_recipe
    import ppu_recipe_light_perf

    return ppu_recipe, ppu_recipe_light_perf


def test_recipe_resolves_only_the_tp_prefill_command(tmp_path, modules):
    recipe, _ = modules
    policy = recipe._load_yaml(POLICY)
    resolved = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(CI_DIR / "ppu_recipe.py"),
                "resolve",
                "--recipe",
                str(ROOT / policy["recipe"]),
                "--policy",
                str(POLICY),
                "--tier",
                "light_perf",
                "--model-dir",
                str(tmp_path),
            ],
            text=True,
        )
    )
    assert resolved["preset"] == policy["tiers"]["light_perf"]["preset"]
    prefill = resolved["argv"]
    assert (
        prefill
        == recipe.resolve_recipe(
            ROOT / policy["recipe"], preset="prefill_light_perf", model_dir=tmp_path
        )["argv"]
    )
    assert prefill[:5] == ["vllm", "bench", "forward", "--model", str(tmp_path)]
    assert "--exclude-sampler" in prefill
    assert prefill[prefill.index("--load-format") + 1] == "dummy"
    assert "--no-enable-prefix-caching" in prefill
    assert "--tool-call-parser" not in prefill
    assert "--engram-config" in prefill
    assert "--max-model-len=102528" in prefill
    assert not any(arg.startswith("--kv-cache-memory-bytes") for arg in prefill)
    assert [prefill[i + 1] for i, flag in enumerate(prefill) if flag == "--case"] == [
        "prefill_4k=4096",
        "prefill_16k=16384",
        "prefill_64k=65536",
        "prefill_100k=102400",
    ]


def test_policy_validation_rejects_non_tp_light_perf_recipe(tmp_path, modules):
    recipe, _ = modules
    policy = recipe._load_yaml(POLICY)
    doc = recipe._load_yaml(ROOT / policy["recipe"])
    flags = doc["model"]["base_args"]
    flags[flags.index("--tensor-parallel-size") + 1] = "1"
    model_recipe = tmp_path / "prefill.yaml"
    model_recipe.write_text(yaml.safe_dump(doc))
    policy["recipe"] = model_recipe.name
    with pytest.raises(recipe.ValidationError, match="requires a TP recipe"):
        recipe.validate_policy_structure(
            policy, context="light_perf", base_dir=tmp_path
        )


def test_810e_policy_resolves_int8_cases_within_its_own_limits(modules):
    recipe, _ = modules
    model = ROOT / recipe._load_yaml(INT8_POLICY)["recipe"]
    resolved = recipe.resolve_recipe(model, policy_path=INT8_POLICY, tier="light_perf")
    other = recipe.resolve_recipe(model, policy_path=POLICY, tier="light_perf")
    assert resolved["preset"] == other["preset"] == "prefill_light_perf"
    assert resolved["ppu_count"] == 8
    assert (resolved["hardware"], resolved["variant"], resolved["precision"]) == (
        "zhenwu_810e",
        "w8a8_int8",
        "w8a8_int8",
    )
    assert resolved["resolved_model"].endswith("-W8A8-INT8")
    assert other["resolved_model"].endswith("-MXFP4-FP8-Engram-MXFP8")
    assert resolved["config_digest"] != other["config_digest"]
    argv = resolved["argv"]
    assert [argv[i + 1] for i, arg in enumerate(argv) if arg == "--case"] == [
        "prefill_4k=4096",
        "prefill_16k=16384",
    ]
    assert "--max-model-len=16384" in argv
    assert "--max-num-batched-tokens=16384" in argv
    assert "--max-num-seqs=1" in argv
    assert argv[argv.index("--kv-cache-dtype") + 1] == "auto"


@pytest.mark.parametrize(
    "command,error",
    [
        (["vllm", "serve"], "vllm bench forward"),
        (
            ["vllm", "bench", "forward", "--output-json", "../prefill.json"],
            "prefill.json",
        ),
        (
            ["vllm", "bench", "forward", "--output-json", "prefill.json"],
            "at least one --case",
        ),
        (
            [
                "vllm",
                "bench",
                "forward",
                "--case",
                "same=1",
                "--case",
                "same=2",
                "--output-json",
                "prefill.json",
            ],
            "unique NAME=SHAPE",
        ),
    ],
)
@pytest.mark.parametrize("variant_override", [False, True])
def test_prefill_preset_rejects_invalid_command(
    modules, command, error, variant_override
):
    recipe, _ = modules
    doc = recipe._load_yaml(ROOT / recipe._load_yaml(POLICY)["recipe"])
    preset = doc["presets"]["prefill_light_perf"]
    settings = preset["variant_overrides"]["w8a8_int8"] if variant_override else preset
    settings["command"] = command
    with pytest.raises(recipe.ValidationError, match=error):
        recipe.validate_serving_recipe_structure(doc, context="test recipe")


def test_trusted_fast_sanity_can_read_legacy_light_perf_policy(tmp_path, modules):
    import ppu_e2e_select

    shutil.copytree(ROOT / "tests/ppu", tmp_path / "tests/ppu")
    path = tmp_path / POLICY.relative_to(ROOT)
    policy = yaml.safe_load(path.read_text())
    policy["tiers"]["light_perf"] = {"groups": {"prefill": {"cases": ["small=128"]}}}
    path.write_text(yaml.safe_dump(policy))
    old = ppu_e2e_select.build_recipe_matrix(
        POLICY.stem, "fast_sanity", repo_root=tmp_path
    )
    assert old == ppu_e2e_select.build_recipe_matrix(POLICY.stem, "fast_sanity")


def test_snapshot_provenance_supports_commit_and_local_cache_ref(tmp_path, modules):
    recipe, runner = modules
    snapshots = tmp_path / "snapshots"
    alias = "local-ci-20261119"
    revision = "a" * 40
    local = runner.snapshot_provenance(snapshots / alias)
    assert local == {
        "checkpoint_source": "hf_snapshot",
        "checkpoint_revision": None,
        "checkpoint_cache_ref": alias,
    }
    recipe.redact_and_verify_public_payload(local)
    assert runner.snapshot_provenance(snapshots / revision) == {
        "checkpoint_source": "hf_snapshot",
        "checkpoint_revision": revision,
    }
    with pytest.raises(
        ValueError, match="Invalid offline checkpoint snapshot reference"
    ):
        runner.snapshot_provenance(snapshots / "invalid ref")


@pytest.mark.parametrize("routing", ["zipf", "balanced"])
def test_result_validation_and_comparison(tmp_path, modules, routing):
    _, runner = modules
    expected = {"prefill_4k": [{"query_len": 4096}]}
    path = tmp_path / "prefill.json"
    rank = {
        "finite": True,
        "routing": routing,
        "latency_us": {
            "timer": "graph_events_rank_max",
            "median": 100,
            "count": 100,
            "samples_us": [100] * 100,
        },
    }
    runner.write_json(
        path,
        [
            {
                "case": "prefill_4k",
                "requests": expected["prefill_4k"],
                "median_us": 100,
                "ranks": [rank] * 8,
            }
        ],
    )
    metrics = runner.read_measurements(
        path, expected, 8, routing=routing, sample_count=100
    )
    wrong_routing = "balanced" if routing == "zipf" else "zipf"
    with pytest.raises(ValueError, match="rank evidence"):
        runner.read_measurements(
            path, expected, 8, routing=wrong_routing, sample_count=100
        )
    with pytest.raises(ValueError, match="rank count"):
        runner.read_measurements(path, expected, 4, routing=routing, sample_count=100)
    baseline = {"schema_version": 1, "config": {"devices": 8}, "metrics": metrics}
    result = runner.assess(baseline, baseline)
    assert result["status"] == "pass"
    assert runner.assess({**baseline, "config": None}, baseline) == {
        **result,
        "config_mismatch": ["devices"],
    }


@pytest.mark.parametrize("capture", [True, False])
@pytest.mark.parametrize(
    "policy_path,chip,device_name",
    [
        (POLICY, "890p", "ZW-M890P"),
        (INT8_POLICY, "810e", "PPU-ZW810E"),
    ],
)
def test_run_launches_resolved_preset_and_round_trips_baseline(
    tmp_path, monkeypatch, modules, capture, policy_path, chip, device_name
):
    recipe, runner = modules
    policy = recipe._load_yaml(policy_path)
    baseline = json.loads(BASELINE.read_text())
    if chip == "810e":
        baseline = {
            "schema_version": 1,
            "metrics": {
                "prefill_4k": {"median_us": 100},
                "prefill_16k": {"median_us": 400},
            },
        }
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    ):
        (checkpoint / name).write_bytes(b"{}\n")
    weight = {"type": "int", "num_bits": 8, "symmetric": True}
    quant = (
        {"quant_method": "mxfp4"}
        if chip == "890p"
        else {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "expert_dtype": "int8",
            "config_groups": {
                "w8a8": {
                    "targets": ["Linear"],
                    "weights": {**weight, "strategy": "channel", "dynamic": False},
                    "input_activations": {
                        **weight,
                        "strategy": "token",
                        "dynamic": True,
                    },
                }
            },
        }
    )
    config = {"model_type": "deepseek_v41"}
    if capture:
        config["text_config"] = {"quantization_config": quant}
    else:
        config["quantization_config"] = quant
    runner.write_json(checkpoint / "config.json", config)
    baseline_name = f"{policy_path.stem}-light-perf.json"
    baseline_path = tmp_path / "tests/e2e/perf/baselines" / chip / baseline_name
    baseline_path.parent.mkdir(parents=True)
    if not capture:
        runner.write_json(baseline_path, baseline)
    runner.write_json(tmp_path / "provenance.json", {"commits": {}})
    image_stack = tmp_path / "image-stack.json"
    runner.write_json(
        image_stack,
        {"sdk_sha256": "e" * 64, "torch_sha256": "f" * 64},
    )

    resolved = recipe.resolve_recipe(
        ROOT / policy["recipe"],
        policy_path=policy_path,
        tier="light_perf",
        model_dir=checkpoint,
    )

    def add_forward_args(parser):
        for flag, value, _ in recipe._parse_flag_entries(resolved["flags"]):
            parser.add_argument(flag, action="store_true" if value is None else "store")
        for flag in (
            "--model",
            "--seed",
            "--kv-len-jitter",
            "--routing",
            "--output-json",
        ):
            parser.add_argument(flag)
        parser.add_argument("--exclude-sampler", action="store_true")
        parser.add_argument("--iters", type=int)
        parser.add_argument("--samples", type=int)
        parser.add_argument("--case", action="append")

    imports = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(
                device_count=lambda: 8, get_device_name=lambda _: device_name
            )
        ),
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *_, **__: checkpoint
        ),
        "vllm.platforms": SimpleNamespace(
            current_platform=SimpleNamespace(is_ppu=lambda: True)
        ),
        "vllm.plugins": SimpleNamespace(load_general_plugins=lambda: None),
        "vllm.benchmarks.forward.main": SimpleNamespace(add_cli_args=add_forward_args),
        "vllm.utils.argparse_utils": SimpleNamespace(
            FlexibleArgumentParser=argparse.ArgumentParser
        ),
        "vllm.benchmarks.forward.shapes": SimpleNamespace(
            parse_case=lambda raw: SimpleNamespace(
                name=raw.partition("=")[0], requests=[]
            )
        ),
    }
    for name, module in imports.items():
        monkeypatch.setitem(sys.modules, name, module)
    launch = Mock()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "run_benchmark", launch)
    measurements = Mock(
        return_value={
            name: {**metric, "cv": 0.0} for name, metric in baseline["metrics"].items()
        }
    )
    monkeypatch.setattr(runner, "read_measurements", measurements)
    args = SimpleNamespace(
        recipe=ROOT / policy["recipe"],
        policy=policy_path,
        results_dir=tmp_path / "results",
        image_stack=image_stack,
        capture_baseline=capture,
        local_checkpoint=checkpoint if capture and chip == "890p" else None,
        assets_map=None,
    )
    if chip == "810e":
        args.assets_map = tmp_path / "assets.json"
        runner.write_json(
            args.assets_map, {"deepseek-v4.1-flash-w8a8-int8": str(checkpoint)}
        )
        imports["huggingface_hub"].snapshot_download = Mock(side_effect=AssertionError)
    if not capture:
        other_chip = "810e" if chip == "890p" else "890p"
        misplaced = baseline_path.parents[1] / other_chip / baseline_name
        misplaced.parent.mkdir()
        baseline_path.rename(misplaced)
        with pytest.raises(FileNotFoundError) as missing:
            runner.run(args)
        assert Path(missing.value.filename) == baseline_path
        launch.assert_not_called()
        misplaced.rename(baseline_path)
    assert runner.run(args) == 0
    launch.assert_called_once()
    assert launch.call_args.args[0] == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--local-addr=127.0.0.1",
        "--shutdown-timeout=20",
        "--nproc-per-node=8",
        "--no-python",
        *resolved["argv"],
    ]
    assert launch.call_args.kwargs["cwd"] == args.results_dir
    measurements.assert_called_once_with(
        args.results_dir / "prefill.json",
        dict.fromkeys(baseline["metrics"], []),
        8,
        routing="zipf",
        sample_count=100,
    )
    summary = json.loads((args.results_dir / "summary.json").read_text())
    assert summary["status"] == "pass"
    measurement = json.loads((args.results_dir / "measurement.json").read_text())
    assert measurement["config"]["hardware"] == resolved["hardware"]
    assert measurement["config"]["precision"] == resolved["precision"]
    assert measurement["config"]["variant"] == resolved["variant"]
    if chip == "810e":
        assert measurement["provenance"]["checkpoint_source"] == "mounted_checkpoint"
    assert "config_mismatch" not in summary
    if capture:
        captured = json.loads((args.results_dir / baseline_name).read_text())
        assert captured == baseline
        assert set(captured) == {"schema_version", "metrics"}
        assert all(
            set(metric) == {"median_us"} for metric in captured["metrics"].values()
        )
    else:
        assert {
            case["case"]: case["status"] for case in summary["cases"]
        } == dict.fromkeys(baseline["metrics"], "PASS")

    runner.write_json(
        checkpoint / "config.json",
        {
            "model_type": "deepseek_v41",
            "quantization_config": {
                "quant_method": "mxfp4" if chip == "810e" else "compressed-tensors"
            },
        },
    )
    launch.reset_mock()
    with pytest.raises(
        ValueError, match=f"Expected a DeepSeek V4.1 {resolved['precision']} checkpoint"
    ):
        runner.run(args)
    launch.assert_not_called()


@pytest.mark.parametrize(
    "devices",
    [
        ["ZW-M890P"] * 8,
        ["PPU-ZW810E"] * 7,
        ["PPU-ZW810E"] * 7 + ["ZW-M890P"],
        ["unknown"] * 8,
    ],
)
def test_light_perf_rejects_wrong_board_or_count(modules, devices):
    _, runner = modules
    with pytest.raises(ValueError, match="requires 8 PPU-ZW810E"):
        runner.baseline_chip({"hardware": "zhenwu_810e", "ppu_count": 8}, devices)


@pytest.mark.parametrize("torch_differs", [False, True])
@pytest.mark.parametrize(
    "median_us, cv, case_status, reason",
    [
        (99, 0, "PASS", "not_applicable"),
        (104.99, 0, "PASS", "not_applicable"),
        (105, 0, "PASS", "not_applicable"),
        (105.00001, 0, "FAIL", "light_perf_regression"),
        (106, 0.10, "FAIL", "light_perf_regression"),
        (104, 0.16, "UNSTABLE", "light_perf_measurement_unstable"),
        (106, 0.16, "FAIL", "light_perf_regression"),
    ],
)
def test_light_perf_regression_threshold(
    modules, median_us, cv, case_status, reason, torch_differs
):
    _, runner = modules
    baseline = {
        "schema_version": 1,
        "config": {"torch_sha256": "baseline"},
        "metrics": {"prefill_4k": {"median_us": 100, "cv": 0}},
    }
    current = {
        **baseline,
        "config": {"torch_sha256": "current" if torch_differs else "baseline"},
        "metrics": {"prefill_4k": {"median_us": median_us, "cv": cv}},
    }
    actual = runner.assess(current, baseline)
    assert actual["cases"][0]["status"] == case_status
    assert actual["failure_reason"] == reason
    assert actual["status"] == ("pass" if case_status == "PASS" else "fail")
    assert actual.get("config_mismatch", []) == (
        ["torch_sha256"] if torch_differs else []
    )


def test_one_regressed_case_is_reported_to_nightly(tmp_path, monkeypatch, modules):
    _, runner = modules
    from ppu_notify_nightly import collect
    from ppu_notify_summary import JobExecution, make_payload

    baseline = json.loads(BASELINE.read_text())
    baseline_us = baseline["metrics"]["prefill_16k"]["median_us"]
    current = {
        **baseline,
        "metrics": {
            **{
                name: {**metric, "cv": 0}
                for name, metric in baseline["metrics"].items()
            },
            "prefill_16k": {"median_us": baseline_us * 1.06, "cv": 0},
        },
    }
    report = runner.assess(current, baseline)
    assert report["status"] == "fail"
    assert sum(case["status"] == "FAIL" for case in report["cases"]) == 1

    private = tmp_path / "private"
    (private / "results").mkdir(parents=True)
    runner.write_json(private / "results/summary.json", report)
    public = tmp_path / "ppu-recipe-light_perf-deepseek-v4.1-flash-123-1"
    public.mkdir()
    summary = tmp_path / "step-summary.md"
    for key, value in {
        "PRIVATE_DIR": str(private),
        "PUBLIC_DIR": str(public),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "RECIPE_OUTCOME": "failure",
        "RETENTION_OUTCOME": "success",
        "GITHUB_REPOSITORY": "example/framework",
        "GITHUB_RUN_ID": "123",
        "NOTIFY_SELECT_RESULT": "success",
        "NOTIFY_BUILD_RESULT": "success",
        "NOTIFY_RECIPE_RESULT": "success",
        "NOTIFY_LEGACY_RESULT": "skipped",
        "NOTIFY_RECIPE_MATRIX": '{"include":[{"key":"atlas"}]}',
        "NOTIFY_LEGACY_MATRIX": "",
        "NOTIFY_LIGHT_PERF_SELECTED": "true",
    }.items():
        monkeypatch.setenv(key, value)
    assert runner.publish() == 0
    assert (tmp_path / "outputs").read_text() == "status=fail\n"
    assert "| +6.00% | FAIL |" in summary.read_text()

    recipe_job = "Recipe model sanity & micro-E2E / Model sanity & micro-E2E atlas"
    light_perf_job = (
        "Lightweight Performance Regression / Light perf deepseek-v4.1-flash"
    )
    artifact = tmp_path / "ppu-recipe-model_sanity-atlas-123-1"
    artifact.mkdir()
    runner.write_json(
        artifact / "summary.json",
        {
            "model_key": "atlas",
            "status": "pass",
            "failure_reason": "not_applicable",
            "gsm8k": {"gate": "pass", "score": 0.9, "golden_score": 0.9},
            "micro_e2e": "pass",
        },
    )
    jobs = {
        recipe_job: JobExecution("success", 1, 201, 60),
        light_perf_job: JobExecution("failure", 1, 202, 720),
    }
    monkeypatch.setattr(
        "ppu_notify_nightly.run_jobs",
        lambda expected: ({name: jobs[name] for name in expected}, 0),
    )
    report = collect(tmp_path)
    rows = report["results"]
    assert [(row["model"], row["status"]) for row in rows] == [
        ("atlas", "pass"),
        ("deepseek-v4.1-flash-light-perf", "fail"),
    ]
    markdown = make_payload(report, {}, 0, version="main")["markdown"]
    assert markdown["title"] == "[vllm-sail | main] PPU Nightly 晨报"
    assert (
        "`deepseek-v4.1-flash-light-perf` · lightweight performance regression"
        in markdown["text"]
    )
    assert "actions/runs/123/job/202" in markdown["text"]
    monkeypatch.setenv("NOTIFY_LIGHT_PERF_SELECTED", "")
    assert collect(tmp_path)["results"] == rows[:1]


@pytest.mark.parametrize(
    "results, recipe_outcome, retention_outcome, reason",
    [
        ("missing", "failure", "success", "model_cache_check_failed"),
        ("legacy_mismatch", "failure", "success", "light_perf_config_mismatch"),
        ("malformed", "success", "success", "light_perf_measurement_failed"),
        ("empty", "success", "success", "light_perf_measurement_failed"),
        ("pass", "success", "failure", "private_retention_failed"),
        ("pass", "success", "success", "not_applicable"),
        ("timeout", "failure", "success", "light_perf_measurement_timeout"),
    ],
)
def test_isolated_publisher_emits_verdict_without_private_details(
    tmp_path, results, recipe_outcome, retention_outcome, reason
):
    private = tmp_path / "private"
    (private / "results").mkdir(parents=True)
    phase = "model_cache_check" if results == "missing" else "light_perf_measurement"
    (private / "recipe-phase.txt").write_text(phase + "\n")
    (private / "runtime.log").write_text("private-runtime-error\n")
    evidence = private / "results/summary.json"
    row = {
        "case": "prefill_4k",
        "status": "PASS",
        "median_us": 100,
        "baseline_us": 100,
        "delta": 0,
    }
    if results == "malformed":
        evidence.write_text("{-private-detail")
    elif results != "missing":
        report = {
            "status": "pass" if results in ("empty", "pass") else "fail",
            "failure_reason": "not_applicable"
            if results in ("empty", "pass")
            else reason,
            "cases": [row] if results == "pass" else [],
        }
        if results in ("legacy_mismatch", "pass"):
            report["config_mismatch"] = ["torch_sha256", "private-detail"]
        evidence.write_text(json.dumps(report))

    public = tmp_path / "public"
    public.mkdir()
    summary = tmp_path / "step-summary.md"
    result = subprocess.run(
        [sys.executable, "-IB", str(CI_DIR / "ppu_recipe_light_perf.py"), "publish"],
        env={
            **os.environ,
            "PRIVATE_DIR": str(private),
            "PUBLIC_DIR": str(public),
            "GITHUB_STEP_SUMMARY": str(summary),
            "GITHUB_OUTPUT": str(tmp_path / "outputs"),
            "RECIPE_OUTCOME": recipe_outcome,
            "RETENTION_OUTCOME": retention_outcome,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    expected = {
        "status": "pass" if reason == "not_applicable" else "fail",
        "failure_reason": reason,
        "cases": [row] if results == "pass" else [],
    }
    if results in ("legacy_mismatch", "pass"):
        expected["config_mismatch"] = ["torch_sha256"]
        assert "Baseline configuration differs in torch_sha256." in summary.read_text()
    assert json.loads((public / "summary.json").read_text()) == expected
    assert (tmp_path / "outputs").read_text() == f"status={expected['status']}\n"
    assert expected["failure_reason"] in summary.read_text()
    for output in (result.stdout, result.stderr, summary.read_text()):
        assert "private-runtime-error" not in output
        assert "private-detail" not in output


@pytest.mark.parametrize(
    "reason, phase",
    [
        ("wheel_verification_failed", "runtime_setup"),
        ("runtime_dependencies_failed", "runtime_setup"),
        ("platform_check_failed", "runtime_setup"),
        ("recipe_validation_failed", "runtime_setup"),
        ("runtime_setup_failed", "runtime_setup"),
        ("model_cache_check_failed", "model_cache_check"),
        ("private_retention_failed", "private_retention"),
        ("light_perf_config_mismatch", "runtime_setup"),
        ("light_perf_measurement_timeout", "lightweight performance regression"),
        ("light_perf_regression", "lightweight performance regression"),
        ("unexpected", "unknown"),
    ],
)
def test_nightly_attributes_light_perf_failures(tmp_path, modules, reason, phase):
    _, runner = modules
    from ppu_notify_nightly import light_perf_evidence

    artifact = tmp_path / "ppu-recipe-light_perf-deepseek-v4.1-flash-123-1"
    artifact.mkdir()
    runner.write_json(
        artifact / "summary.json",
        {"status": "fail", "failure_reason": reason, "cases": []},
    )
    assert light_perf_evidence(tmp_path, "123", 1) == ("fail", phase, None, None)


@pytest.mark.parametrize("launch_signal", [None, signal.SIGTERM, signal.SIGINT])
def test_light_perf_timeout_or_cancellation_stops_launcher(
    tmp_path, monkeypatch, modules, launch_signal
):
    _, runner = modules
    launch = subprocess.Popen
    processes = []

    def track(*args, **kwargs):
        assert kwargs["start_new_session"] is True
        proc = launch(*args, **kwargs)
        processes.append(proc)
        if launch_signal is not None:
            os.kill(os.getpid(), launch_signal)
        return proc

    monkeypatch.setattr(subprocess, "Popen", track)
    monkeypatch.setattr(runner, "BENCHMARK_TIMEOUT_S", 0.1)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    argv = [sys.executable, "-c", "import time; time.sleep(60)"]
    expected = subprocess.TimeoutExpired if launch_signal is None else SystemExit
    with (tmp_path / "log").open("w") as log, pytest.raises(expected) as error:
        runner.run_benchmark(argv, os.environ, log)
    if launch_signal is not None:
        assert error.value.code == 128 + launch_signal
    assert len(processes) == 1
    assert processes[0].returncode in (-signal.SIGTERM, -signal.SIGKILL)
    assert all(signal.getsignal(sig) == handler for sig, handler in handlers.items())


@pytest.mark.parametrize(
    "models, scheduled, enabled, skip_build, light_perf",
    [
        ("light_perf:deepseek-v4.1-flash", False, False, False, True),
        ("", True, False, False, False),
        ("", True, True, False, True),
        ("recipe:deepseek-v4.1-flash", False, False, False, False),
        ("recipe:all", False, False, False, False),
        ("", False, False, True, False),
    ],
)
def test_nightly_selection(
    tmp_path, models, scheduled, enabled, skip_build, light_perf
):
    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(s for s in flow["jobs"]["select"]["steps"] if s.get("id") == "select")
    assert step["env"]["SCHEDULED_LIGHT_PERF_ENABLED"] == "false"
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "output"
    env = {
        **os.environ,
        "TARGET_SHA": "b" * 40,
        "GITHUB_OUTPUT": str(output),
        "MODELS": models,
        "SKIP_WHEEL_BUILD": str(skip_build).lower(),
        "RECIPE_PUBLIC_ENABLED": "true",
        "SCHEDULED_RECIPE_ENABLED": str(scheduled).lower(),
        "SCHEDULED_LIGHT_PERF_ENABLED": str(enabled).lower(),
    }
    subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, env=env, check=True)
    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert (values.get("run_light_perf") == "true") is light_perf
    if models.startswith("light_perf:"):
        assert not values.get("matrix") and values.get("run_recipe") != "true"
        assert values.get("run_recipe_810e") != "true"
        assert values["full_run"] == "false"
    elif models.startswith("recipe:"):
        assert "matrix" not in values
        if models == "recipe:all":
            assert values["recipe_models"] == ""
            assert values["full_run"] == "true"
            assert json.loads(values["recipe_matrix"])["include"]
        else:
            assert values["recipe_models"] == "deepseek-v4.1-flash"
            assert (
                json.loads(values["recipe_matrix"])["include"][0]["key"]
                == "deepseek-v4.1-flash"
            )
    else:
        assert "matrix" not in values
        assert values["recipe_models"] == ""
        assert values["run_recipe"] == "true"
        assert values["full_run"] == "true"
        assert json.loads(values["recipe_matrix"])["include"]


def test_nightly_rejects_unprefixed_model_key(tmp_path):
    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(s for s in flow["jobs"]["select"]["steps"] if s.get("id") == "select")
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "output"
    selection = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "TARGET_SHA": "b" * 40,
            "GITHUB_OUTPUT": str(output),
            "MODELS": "deepseek-v4-int8",
            "SKIP_WHEEL_BUILD": "false",
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": "false",
            "SCHEDULED_LIGHT_PERF_ENABLED": "false",
        },
        capture_output=True,
        text=True,
    )
    assert selection.returncode != 0
    assert "recipe:" in selection.stderr
    assert "unprefixed model keys" in selection.stderr
    assert not output.exists()


@pytest.mark.parametrize("scheduled", [False, True])
def test_nightly_rejects_light_perf_when_target_has_no_policy_tier(tmp_path, scheduled):
    target = tmp_path / "target"
    policy = yaml.safe_load(POLICY.read_text())
    # Simulate an earlier checkout that contains the serving recipe and its fast tier.
    policy["tiers"] = {"fast_sanity": policy["tiers"]["fast_sanity"]}
    for path in (
        CI_DIR / "ppu_recipe.py",
        CI_DIR / "ppu_e2e_select.py",
        ROOT / policy["recipe"],
    ):
        copy = target / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_bytes(path.read_bytes())
    target_policy = target / POLICY.relative_to(ROOT)
    target_policy.parent.mkdir(parents=True)
    target_policy.write_text(yaml.safe_dump(policy))

    flow = yaml.safe_load(
        (ROOT / ".github/workflows/ppu-accuracy-nightly.yaml").read_text()
    )
    step = next(
        step for step in flow["jobs"]["select"]["steps"] if step.get("id") == "select"
    )
    script = step["run"].split("python3 - <<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    output = tmp_path / "outputs"
    selection = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=target,
        env={
            **os.environ,
            "TARGET_SHA": "b" * 40,
            "GITHUB_OUTPUT": str(output),
            "MODELS": "" if scheduled else "light_perf:deepseek-v4.1-flash",
            "SKIP_WHEEL_BUILD": "false",
            "RECIPE_PUBLIC_ENABLED": "true",
            "SCHEDULED_RECIPE_ENABLED": str(scheduled).lower(),
            "SCHEDULED_LIGHT_PERF_ENABLED": str(scheduled).lower(),
        },
        capture_output=True,
        text=True,
    )
    assert selection.returncode != 0
    assert (
        "Light perf policy is unavailable for the selected target_ref"
        in selection.stderr
    )
    assert "has no tier 'light_perf'" in selection.stderr
    assert not output.exists()

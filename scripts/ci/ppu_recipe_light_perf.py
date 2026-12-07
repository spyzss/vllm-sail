# SPDX-License-Identifier: Apache-2.0
"""Run and report recipe-backed lightweight performance regression tests."""

import argparse
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "tests/e2e/perf"))
ITERS = 20
SAMPLES = 5
BENCHMARK_TIMEOUT_S = 45 * 60
VLLM_CLI_MODULE = "vllm.entrypoints.cli.main"
REGRESSION_LIMIT = Decimal("1.05")
MAX_CV = 0.15
CASE_NAME = re.compile(r"[a-z0-9_]{1,64}")
BASELINE_SCHEMA_VERSION = 2
BASELINE_CONFIG_FIELDS = (
    "benchmark_args_sha256",
    "checkpoint_files_sha256",
    "devices",
    "kv_cache_memory_bytes",
    "recipe_config_digest",
    "sdk_sha256",
    "torch_sha256",
)
# The trusted publisher can also receive summaries from older target refs.
PUBLISHED_CONFIG_FIELDS = (*BASELINE_CONFIG_FIELDS, "benchmark_args", "groups")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot_provenance(checkpoint):
    cache_ref = checkpoint.name
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", cache_ref):
        raise ValueError("Invalid offline checkpoint snapshot reference")
    provenance = {"checkpoint_source": "hf_snapshot", "checkpoint_revision": None}
    if re.fullmatch(r"[0-9a-f]{40}", cache_ref):
        provenance["checkpoint_revision"] = cache_ref
    else:
        provenance["checkpoint_cache_ref"] = cache_ref
    return provenance


def commands(
    resolved, groups, checkpoint, results_dir, *, routing="zipf", exclude_sampler=True
):
    from ppu_recipe import _parse_flag_entries, _render_entries

    sampler_options = ["--exclude-sampler"] if exclude_sampler else []
    ignored = {"--enable-auto-tool-choice", "--tool-call-parser", "--reasoning-parser"}
    result = {}
    for name, group in groups.items():
        limits = {
            "--" + key.replace("_", "-"): str(value)
            for key, value in group.items()
            if key != "cases"
        }
        flags = _render_entries(
            [
                entry
                for entry in _parse_flag_entries(resolved["flags"])
                if entry[0] not in ignored and entry[0] not in limits
            ]
        )
        result[name] = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            # c10d also advertises a bootstrap address to the local ranks.
            "--local-addr=127.0.0.1",
            # Give the elastic agent time to terminate its worker groups.
            "--shutdown-timeout=20",
            f"--nproc-per-node={resolved['ppu_count']}",
            "-m",
            VLLM_CLI_MODULE,
            "bench",
            "forward",
            "--model",
            str(checkpoint),
            *flags,
            *(f"{key}={value}" for key, value in limits.items()),
            "--seed",
            "0",
            "--kv-len-jitter",
            "0",
            "--routing",
            routing,
            *sampler_options,
            "--iters",
            str(ITERS),
            "--samples",
            str(SAMPLES),
        ]
        for case in group["cases"]:
            result[name].extend(("--case", case))
        result[name].extend(("--output-json", str(results_dir / f"{name}.json")))
    return result


def benchmark_args(argv, model_id):
    args = argv[argv.index(VLLM_CLI_MODULE) + 1 : -2]
    args[args.index("--model") + 1] = model_id
    # Earlier vLLM builds excluded sampling by default when recording the baseline.
    return [arg for arg in args if arg != "--exclude-sampler"]


def fingerprint(data):
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def baseline_config(common_config, argv, cases):
    """Record how the baseline was measured without embedding the command."""
    from ppu_recipe import _flag_value, _parse_flag_entries

    kv_cache_limit = _flag_value(
        _parse_flag_entries(argv[2:]), "--kv-cache-memory-bytes"
    )
    return {
        **common_config,
        "benchmark_args_sha256": fingerprint(argv),
        "case_shapes_sha256": fingerprint(sorted(cases)),
        "kv_cache_memory_bytes": kv_cache_limit,
    }


def run_benchmark(argv, env, log):
    from ppu_recipe_runner import _stop_server as stop_process_group

    from scripts.eval.ppu_model_sanity import defer_termination_signals

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    previous_handler = signal.signal(signal.SIGTERM, interrupted)
    try:
        process = None
        try:
            with defer_termination_signals() as launch_signals:
                process = subprocess.Popen(
                    argv,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if launch_signals:
                raise SystemExit(128 + launch_signals[-1])
            returncode = process.wait(timeout=BENCHMARK_TIMEOUT_S)
        finally:
            if process is not None and process.returncode != 0:
                with defer_termination_signals():
                    stop_process_group(process)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    if returncode:
        raise subprocess.CalledProcessError(returncode, argv)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_measurements(path, expected, rank_count, *, routing="zipf"):
    from _baseline_store import compute_cv

    data = json.loads(path.read_text())
    if not isinstance(data, list) or len(data) != len(expected):
        raise ValueError("Expected one benchmark result per case")
    metrics = {}
    for row in data:
        name = row["case"]
        if name in metrics or name not in expected or row["requests"] != expected[name]:
            raise ValueError("Unexpected benchmark case or request shape")
        ranks = row["ranks"]
        median = row["median_us"]
        if not positive(median) or len(ranks) != rank_count:
            raise ValueError("Invalid benchmark median or rank count")
        for rank in ranks:
            latency = rank["latency_us"]
            if (
                rank["finite"] is not True
                or rank["routing"] != routing
                or latency["timer"] != "graph_events_rank_max"
                or latency["median"] != median
                or latency["count"] != ITERS * SAMPLES
                or len(latency["samples_us"]) != ITERS * SAMPLES
                or not all(positive(sample) for sample in latency["samples_us"])
            ):
                raise ValueError("Invalid benchmark rank evidence")
        metrics[name] = {
            "median_us": median,
            "cv": compute_cv(ranks[0]["latency_us"]["samples_us"]),
        }
    return metrics


def load_baseline(path, expected, case_shapes_sha256):
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Missing light perf baseline {path.name}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid light perf baseline JSON in {path.name}") from error
    if (
        not isinstance(baseline, dict)
        or baseline.get("schema_version") != BASELINE_SCHEMA_VERSION
    ):
        raise ValueError(f"Unsupported light perf baseline schema in {path.name}")
    config, metrics = baseline.get("config"), baseline.get("metrics")
    if (
        not isinstance(config, dict)
        or config.get("case_shapes_sha256") != case_shapes_sha256
        or not isinstance(metrics, dict)
        or metrics.keys() != expected.keys()
    ):
        raise ValueError(f"Baseline {path.name} must match the configured case shapes")
    for name, metric in metrics.items():
        if (
            not isinstance(metric, dict)
            or not positive(metric.get("median_us"))
            or type(metric.get("cv")) not in (int, float)
            or not 0 <= metric["cv"] <= MAX_CV
        ):
            raise ValueError(
                f"Invalid light perf baseline metric for {name} in {path.name}"
            )
    return baseline


def assess(measurements, baselines):
    rows = []
    config_mismatch = set()
    for group, current in measurements.items():
        baseline = baselines[group]
        config_mismatch.update(
            field
            for field in BASELINE_CONFIG_FIELDS
            if baseline["config"].get(field) != current["config"].get(field)
        )
        for name, metric in current["metrics"].items():
            baseline_us = baseline["metrics"][name]["median_us"]
            median_us = metric["median_us"]
            if Decimal(str(median_us)) > Decimal(str(baseline_us)) * REGRESSION_LIMIT:
                status = "FAIL"
            elif metric["cv"] > MAX_CV:
                status = "UNSTABLE"
            else:
                status = "PASS"
            rows.append(
                {
                    "case": name,
                    "status": status,
                    "median_us": median_us,
                    "baseline_us": baseline_us,
                    "delta": (median_us - baseline_us) / baseline_us,
                }
            )
    failed = {row["status"] for row in rows}
    reason = (
        "light_perf_regression"
        if "FAIL" in failed
        else "light_perf_measurement_unstable"
        if "UNSTABLE" in failed
        else "not_applicable"
    )
    summary = {
        "status": "pass" if reason == "not_applicable" else "fail",
        "failure_reason": reason,
        "cases": rows,
    }
    if config_mismatch:
        summary["config_mismatch"] = sorted(config_mismatch)
    return summary


def run(args):
    from dataclasses import asdict

    import torch
    from huggingface_hub import snapshot_download
    from ppu_recipe import _load_yaml, redact_and_verify_public_payload, resolve_recipe
    from vllm.benchmarks.forward.main import add_cli_args
    from vllm.benchmarks.forward.shapes import parse_case
    from vllm.platforms import current_platform
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    output = args.results_dir
    output.mkdir(parents=True, exist_ok=True)
    policy = _load_yaml(args.policy)
    resolved = resolve_recipe(args.recipe, policy_path=args.policy, tier="light_perf")
    groups = policy["tiers"]["light_perf"]["groups"]
    count = resolved["ppu_count"]
    devices = [
        torch.cuda.get_device_name(rank) for rank in range(torch.cuda.device_count())
    ]
    if not current_platform.is_ppu() or devices != ["ZW-M890P"] * count or count != 8:
        raise ValueError("Lightweight performance regression requires eight M890 PPUs")
    if args.local_checkpoint is not None:
        if not args.capture_baseline or not args.local_checkpoint.is_absolute():
            raise ValueError("Local checkpoint paths require explicit baseline capture")
        checkpoint = args.local_checkpoint
        checkpoint_info = {
            "checkpoint_source": "local_export",
            "checkpoint_revision": None,
        }
    else:
        checkpoint = Path(
            snapshot_download(resolved["resolved_model"], local_files_only=True)
        )
        checkpoint_info = snapshot_provenance(checkpoint)
    # The mounted export and the CI cache can use different directory layouts.
    checkpoint_files = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
    )
    checkpoint_hashes = {
        name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        for name in checkpoint_files
    }
    provenance = json.loads((output.parent / "provenance.json").read_text())
    stack = json.loads(args.image_stack.read_text())
    forward_parser = FlexibleArgumentParser(add_help=False)
    add_cli_args(forward_parser)
    options = forward_parser._option_string_actions
    # Prebuilt vLLM images can predate Zipf routing and timed sampling.
    routing = "zipf" if "zipf" in options["--routing"].choices else "balanced"
    cmd = commands(
        resolved,
        groups,
        checkpoint,
        output,
        routing=routing,
        exclude_sampler="--exclude-sampler" in options,
    )
    common_config = {
        "recipe_config_digest": resolved["config_digest"],
        "checkpoint_files_sha256": checkpoint_hashes,
        "devices": devices,
        "sdk_sha256": stack["sdk_sha256"],
        "torch_sha256": stack["torch_sha256"],
    }
    normalized_commands = {
        name: benchmark_args(argv, resolved["hf_model_id"])
        for name, argv in cmd.items()
    }
    current = {
        "schema_version": 1,
        "config": {
            **common_config,
            "groups": groups,
            "benchmark_args": normalized_commands,
        },
        "provenance": {
            "commits": provenance["commits"],
            "hardware": resolved["hardware"],
            "policy": args.policy.stem,
            "precision": resolved["precision"],
            "preset": resolved["preset"],
            "variant": resolved["variant"],
            **checkpoint_info,
            "runtime_image_digest": provenance.get("runtime_image_digest"),
            "runtime_image_id": provenance.get("runtime_image_id"),
        },
        "metrics": {},
    }
    baseline_dir = (
        output if args.capture_baseline else ROOT / "tests/e2e/perf/baselines/890p"
    )
    baseline_paths = {
        name: baseline_dir / f"{args.policy.stem}-{name}.json" for name in groups
    }
    expected = {}
    baselines = {}
    measurements = {}
    for name, group in groups.items():
        cases = [parse_case(raw) for raw in group["cases"]]
        expected[name] = {
            case.name: [asdict(req) for req in case.requests] for case in cases
        }
        config = baseline_config(
            common_config, normalized_commands[name], group["cases"]
        )
        measurements[name] = {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "config": config,
            "provenance": current["provenance"],
        }
        if not args.capture_baseline:
            baselines[name] = load_baseline(
                baseline_paths[name], expected[name], config["case_shapes_sha256"]
            )

    write_json(output / "commands.json", {"argv": cmd, "env": resolved["server_env"]})
    env = {**os.environ, **resolved["server_env"]}
    for name, argv in cmd.items():
        try:
            with (output / f"{name}.log").open("w") as log:
                run_benchmark(argv, env, log)
        except subprocess.TimeoutExpired:
            print(
                f"Light perf benchmark exceeded {BENCHMARK_TIMEOUT_S} seconds",
                file=sys.stderr,
            )
            write_json(
                output / "summary.json",
                {
                    "status": "fail",
                    "failure_reason": "light_perf_measurement_timeout",
                    "cases": [],
                },
            )
            return 1
        metrics = read_measurements(
            output / f"{name}.json", expected[name], count, routing=routing
        )
        measurements[name]["metrics"] = metrics
        current["metrics"].update(metrics)
    redact_and_verify_public_payload(current)
    write_json(output / "measurement.json", current)

    if args.capture_baseline:
        if any(metric["cv"] > MAX_CV for metric in current["metrics"].values()):
            raise ValueError("Cannot capture unstable light perf measurements")
        for name, measurement in measurements.items():
            write_json(baseline_paths[name], measurement)
        summary = {"status": "pass", "failure_reason": "not_applicable", "cases": []}
    else:
        summary = assess(measurements, baselines)
    write_json(output / "summary.json", summary)
    return 0 if summary["status"] == "pass" else 1


def publish():
    # The runner host can have an older system Python than the runtime image.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ppu_recipe_diagnostics import failure_reason

    artifacts = Path(os.environ["PRIVATE_DIR"])
    private = artifacts / "results"
    public = Path(os.environ["PUBLIC_DIR"])
    status = "fail"
    reason = failure_reason(artifacts, "light_perf")
    rows = []
    config_mismatch = []
    try:
        path = private / "summary.json"
        if not stat.S_ISDIR(private.lstat().st_mode):
            raise ValueError("Expected regular result directory")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 64 * 1024:
            raise ValueError("Expected bounded regular summary")
        report = json.loads(path.read_text())
        if report["status"] == "fail" and report["failure_reason"] in {
            # Older target refs can fail this check before measuring.
            "light_perf_config_mismatch",
            "light_perf_regression",
            "light_perf_measurement_timeout",
            "light_perf_measurement_unstable",
        }:
            reason = report["failure_reason"]
        reported_mismatch = report.get("config_mismatch")
        if isinstance(reported_mismatch, list):
            config_mismatch = [
                field for field in PUBLISHED_CONFIG_FIELDS if field in reported_mismatch
            ]
        cases = report["cases"]
        if not isinstance(cases, list):
            raise ValueError("Expected a list of light perf results")
        for row in cases:
            if (
                CASE_NAME.fullmatch(row["case"])
                and row["status"] in {"PASS", "FAIL", "UNSTABLE"}
                and positive(row["median_us"])
                and positive(row["baseline_us"])
                and type(row["delta"]) in (int, float)
                and math.isfinite(row["delta"])
            ):
                rows.append(
                    {
                        key: row[key]
                        for key in (
                            "case",
                            "status",
                            "median_us",
                            "baseline_us",
                            "delta",
                        )
                    }
                )
        if (
            os.environ["RECIPE_OUTCOME"] == "success"
            and report["status"] == "pass"
            and report["failure_reason"] == "not_applicable"
            and rows
            and len(cases) == len(rows)
            and all(row["status"] == "PASS" for row in rows)
        ):
            status = "pass"
            reason = "not_applicable"
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    if os.environ["RETENTION_OUTCOME"] == "failure":
        status = "fail"
        reason = "private_retention_failed"
    summary = {"status": status, "failure_reason": reason, "cases": rows}
    if config_mismatch:
        summary["config_mismatch"] = config_mismatch
    write_json(public / "summary.json", summary)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        stream.write(
            f"### Lightweight Performance Regression\n\nResult: **{status}** ({reason})\n\n"
            "A case fails when its median latency is more than 5% above baseline.\n\n"
        )
        if config_mismatch:
            stream.write(
                f"Baseline configuration differs in {', '.join(config_mismatch)}.\n\n"
            )
        if rows:
            stream.write(
                "| Case | Current (µs) | Baseline (µs) | Change | Result |\n"
                "| --- | ---: | ---: | ---: | --- |\n"
            )
            for row in rows:
                stream.write(
                    f"| {row['case']} | {row['median_us']:.2f} | "
                    f"{row['baseline_us']:.2f} | {row['delta']:+.2%} | {row['status']} |\n"
                )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
        stream.write(f"status={status}\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action")
    run_parser = sub.add_parser("run")
    for name in ("recipe", "policy", "results-dir", "image-stack"):
        run_parser.add_argument(f"--{name}", type=Path, required=True)
    run_parser.add_argument("--capture-baseline", action="store_true")
    run_parser.add_argument("--local-checkpoint", type=Path)
    sub.add_parser("publish")
    args = parser.parse_args()
    if args.action is None:
        parser.error("the following arguments are required: action")
    return run(args) if args.action == "run" else publish()


if __name__ == "__main__":
    raise SystemExit(main())

# Verification Guide

Validate the same package installation, SDK and hardware that will run the
workload. Keep the results of each check separate:

| Check | What it establishes |
| --- | --- |
| CPU unit tests | Python behavior, registration contracts and packaging invariants |
| Source regeneration checks | Generated upstream kernels match their declared inputs |
| HGGC build | Selected sources compile and link for the requested targets |
| Extension imports and strict preflight | Libraries load and representative operations are registered |
| Device correctness tests | Tested kernels match their numerical references on that device |
| Model run | The tested checkpoint and configuration complete inference |
| Benchmark | Performance under the recorded workload and environment |

Passing one check does not imply the later checks pass. A skipped test provides
no execution evidence for that feature.

## 1. Record the environment

After following [Installation](../getting_started/installation.md), run:

```bash
git rev-parse HEAD
python -c "from vllm_sail import collect_env; collect_env()"
python -c "import vllm_sail; print(vllm_sail.__file__)"
```

Record the PPU model and count, SDK version, SAIL PyTorch version, vLLM revision
and plugin revision. Confirm the printed package path points to the installation
being tested. A source checkout can shadow a separately installed native wheel.

Run the four-library import and strict preflight commands in
[Check the installation](../getting_started/installation.md#4-check-the-installation).
Resolve shared-library errors before running a model.

## 2. Run unit tests

From the plugin checkout, using its test environment:

```bash
python -m pytest tests/ut -q
```

The Python 3.10–3.13 CPU matrix uses only `requirements/dev.txt` and selects UT
that need no torch, vLLM, upstream checkout or device. The PPU pin-UT lane runs
the remaining source, installed-runtime and device UT with the exact upstream
checkout prepared. The selections are complementary: each UT belongs to one
runner tier, though CPU tests repeat across Python versions. Investigate failures
and report skips; skips are not passing runtime evidence.

Compatibility UT may intentionally import the plugin checkout beside installed
vLLM and torch. Record those import paths and set `VLLM_SOURCE_ROOT` to the same
exact upstream revision even when source-marked cases are deselected. This UT
mode does not verify the installed plugin wheel: separately compare its full
package contents with the wheel and run native imports, device tests and models
from that verified installation.

### Check upstream source compatibility

Tests live with the feature they cover, independently of the vLLM release that
introduced them. Tests marked `upstream_source` read a selected vLLM checkout
without importing vLLM, torch or the SDK:

```bash
VLLM_SOURCE_ROOT=/path/to/vllm python -m pytest tests/ut -q -rs \
  -m upstream_source --require-upstream-source
```

`VLLM_SOURCE_ROOT` names the checkout root containing `vllm/__init__.py`.
Without it, ordinary CPU runs skip source-dependent checks. The required-source
option makes a missing or invalid checkout an error, so CI cannot silently
skip these checks. The source tests cover selected upstream call sites, keyword
compatibility, quantization behavior and imported consumer inventories. They do
not establish that module imports, patch installation or device inference work.

### CI jobs

The [CPU matrix](../../.github/workflows/ut.yaml) runs for PRs through an
authorized `/ci run`, as well as pushes to `main` or `master` and manual dispatch.
Opening or updating a PR does not start it. CPU UT runs independently of the
PPU build, and both tiers contribute to the tested head's `PPU CI` status:

| Job | Environment and checks | Failure handling |
| --- | --- | --- |
| CPU UT | Python 3.10–3.13; only `requirements/dev.txt`; excludes `upstream_source`, `requires_runtime`, `ppu`, `cap80` and `cap89`; branch coverage | Test failure fails the workflow; coverage-upload failure does not |
| PPU pin UT | Installed vLLM, SAIL PyTorch, profiling tooling and PPU runtime; runs the complementary source/runtime/device UT selection | Missing source or test failure fails the PPU gate |

The selections are disjoint and cover all collected UT. Runtime requirements
must be marked on each mixed-file test, not on its fixture; fully runtime-only
modules can carry a module mark. No-vLLM-only contracts and pure Python logic
remain in the CPU lane. Dependency or platform skips are not passing evidence.

Pin-UT reads the full SHA in
[verified main commit](../../.github/vllm-main-verified.commit), verifies the
upstream checkout and mounts it read-only as `VLLM_SOURCE_ROOT`. It requires
that source path, so source contracts and independent packing references cannot
silently fall back to an absent checkout. Update the pin only after qualifying
that exact revision. Repository branch protection determines the merge gate.

The separate [upstream canary](../../.github/workflows/upstream-canary.yaml) runs
weekly on Tuesday at 03:17 UTC and on manual dispatch. It installs upstream
`main` and checks patch drift. A drift failure opens or updates the tracking
issue and fails the job. Installation failure stops before that report step.
This scheduled check does not replace PR checks, and none of these public CPU
jobs runs PPU inference or `tests/e2e`.

### Recipe sanity results

The PR recipe job runs every model policy with a `fast_sanity` tier by default.
PRs on pre-Recipe branches run the legacy Qwen smoke, which is also available
through the manual PPU debug workflow.
The registered accuracy nightly runs `model_sanity` (including GSM8K and
micro-E2E). When recipes are enabled, scheduled Nightly skips the legacy
accuracy cases covered by recipes. Other cases still run on the legacy lane.
With recipes disabled, the full legacy matrix runs; manual legacy case
selection is unchanged.
Each replacement is declared in the model policy's `replaces_legacy_cases`
list and requires a matching legacy accuracy case and a `model_sanity` tier.
See [PPU Recipe CI Matrix](../../tests/ppu/README.md) for the generated table
of active PR `fast_sanity`, Nightly `model_sanity`, and remaining legacy
Nightly configurations.

The runner administrator must
set `PPU_CI_PRIVATE_RESULTS_ROOT` in the runner service environment on every
eligible runner to retain private results after the runtime container exits.
Provision a persistent root outside the job workspace and temporary storage with
mode `0700` or `0755`. The `vllm-sail` subdirectory must be `0700` and writable
by the runner service identity. Pre-create it if the runner cannot write to the
root. Mode `0755` allows others to list the root, not to enter the private
subdirectory. Retained directories and files use modes `0700` and `0600`.
Set an operator-managed cleanup policy based on the baseline comparison window
and available space; remove expired run attempts and abandoned staging directories
only when no writer is active.

The console, job summary, and downloadable summary report the recipe outcome,
retention status (`retained`, `not_configured`, or `failed`), and an allowlisted
recipe failure reason. For example, `server_readiness_timeout` means the server
did not become ready; `gsm8k_gate_failed` means evaluation produced a result
that did not satisfy the golden gate. Unclassified failures report `unknown`.
The nightly job summary and downloadable
artifact also report aggregate GSM8K accuracy, sample counts, golden score,
gate bounds and verdict, micro-E2E verdict, and baseline completeness. They
never include raw results, per-question scores, provenance, or logs. Metrics
that were not produced are reported as unavailable. An unset or empty variable
warns in either tier without changing the recipe verdict; no private baseline
is retained for that run. A configured copy failure still fails either job.
Private retention includes the launcher, container and model-server logs that
were produced, even when a failed recipe did not write a result summary.
`retained` confirms a private copy, not a complete or comparable GSM8K baseline.

### Upstream test reuse

Upstream reuse runs on a single M890 card in the authorized PPU pipeline, not
automatically on PRs or a nightly schedule. Trusted CI selects its Docker
runtime in the workflow. PR Preview uses the runner's existing runtime.
Upstream reuse enables the SAIL plugin with the validated CI wheels and
preserves the image's torch/torchvision stack. It reuses the image's pytest,
tblib, Numba and Transformers when they satisfy the test environment. Older
images get any missing packages installed under the image constraints.

The container reads `HF_HOME=/nas_aisw/datasets/hf_cache` in offline mode. The
cache and `/nas_aisw/datasets/checkpoints/LLM` are mounted read-only at their host
paths, so snapshot symlinks into the checkpoint tree remain valid. Imported
model code uses a writable temporary `HF_MODULES_CACHE`; no checkpoints are
downloaded or modified. Missing model files still fail strict reuse, including
cache entries whose snapshot directory exists but is empty. Diagnostics record
the cache and checkpoint paths.

For a local diagnostic in a prepared CPU environment with the exact upstream
checkout, run the CPU entries with plugin loading disabled. This checks upstream
behavior only and is not PPU qualification:

```bash
VLLM_PLUGINS='' VLLM_TARGET_DEVICE=cpu VLLM_SOURCE_ROOT=/path/to/pinned/vllm \
  python -m pytest tests/upstream_reuse -q -rs \
  -m "upstream_source and not ppu" --require-upstream-source \
  --strict-upstream-reuse --upstream-reuse-target=cpu \
  --upstream-reuse-report-dir=/path/to/reuse-report
```

Strict reuse requires each active entry to collect its declared minimum and
actually pass at least one upstream case. Missing dependencies, import errors,
empty runs and undeclared skips fail CI. Parked entries do not count as coverage.
Reviewed skips identify the node, reason and maximum count; an all-skipped entry
still fails. Reports retain per-entry JUnit XML, logs and execution counts.
On offline runners, only Hugging Face repositories explicitly declared for the
selected tests are checked before pytest. Pooling reuse excludes the two
embedding-dimension cases that require Hugging Face model configuration. The
39 remaining cases run offline without Hub cache dependencies and are required
by the gate. This does not qualify either embedding model's support.

The PPU pipeline consumes validated wheels for single-card M890 reuse, records
source/wheel/upstream identities and verifies installed-package imports and the
SDK/Torch stack. 810E is explicitly deferred because no CI runner is available.
The authorized `/ci run` dispatcher uses default-branch workflow definitions;
new reusable-job wiring becomes active after merge. Before merge, the existing
`ci-preview` PR path can execute the changed pipeline for validation. Neither a
local CPU run nor a deferred device establishes M890 or 810E correctness.
Sources without `scripts/ci/ppu_upstream_reuse.sh`, such as release branches
cut before this lane, skip M890 reuse and the PPU CI gate accepts that skip.

## 3. Run device correctness tests

In the PPU environment, install `requirements/dev.txt`. Use an editable native
plugin build in the checkout, or ensure the test process imports the installed
wheel as described above. Start with activation and the affected feature:

```bash
pytest tests/e2e/test_native_activation.py -q -rs
pytest tests/e2e/test_deepseek_v4_native.py -q -rs
pytest tests/e2e/test_mxfp4_prepare.py -q -rs
pytest tests/e2e/tier_b/test_norm_quant.py -q -rs
```

The [`tests/e2e`](../../tests/e2e) directory also contains linear-attention,
indexer, cache and model-specific kernel tests. Select the relevant tests for
the change; run the full suite when qualifying an environment:

```bash
pytest tests/e2e -q -rs
```

These tests require a real PPU and the applicable SDK libraries. Verify that the
intended tests actually ran. Include dtype, shape, tolerance and device in a
correctness report, and test both architecture targets when claiming both.

Capability markers restrict tests to one chip: `cap80` runs only on compute
capability 8.0 (Zhenwu 810E) and `cap89` only on 8.9 (Zhenwu M890); other
devices skip them. `perf` marks performance benchmarks and `model_e2e` marks
offline model end-to-end tests. Select or exclude them with `-m`, for example
`pytest tests/e2e -q -rs -m "not perf"`.

### GDN fused MTP decode

Run the native GDN MTP accuracy matrix with a native plugin build:

```bash
python -m pytest tests/e2e/gdn/test_gdn_fused_mtp.py -q -rs \
  -o junit_family=xunit1 --junitxml=gdn-mtp-accuracy.xml
```

The tests call the native fused op directly and force the unfused reference onto
Triton, bypassing PLA. Selected cases also compare with an independent eager
PyTorch reference. On PPU, a missing native dispatch registration fails the
suite rather than skipping it.

Coverage includes all supported head ratios, BF16/FP32 recurrent state and norm
weights, FP16/BF16/FP32 gate bias, SiLU/sigmoid output gates, MTP lengths 1–8,
strided rows and state slots, padding and NULL slots, and repeated accepted-token
rewind with changing request lengths. Every round checks outputs, candidate
state writes, unused state storage and output-buffer guards. The suite also
tests numerical boundaries and the layer's post-convolution entry point.

The native-versus-Triton output keeps upstream's relative-L2 limit of `5e-4`;
pointwise output/state comparisons retain the upstream model-path tolerances
`atol=rtol=3e-2`. Each written slot additionally has a relative-L2 limit of `3e-2`.
Untouched slots and buffer guards must remain bitwise identical. The JUnit file
records relative-L2 and maximum absolute errors per round. These limits are
source-derived, not calibrated from a PPU run; investigate failures before
changing them.

The independent oracle has worked-example CPU tests that run when torch is
available:

```bash
python -m pytest tests/ut/test_gdn_mtp_reference.py -q
```

CPU oracle tests and device-test collection do not establish native accuracy.
Record actual execution counts and skips from the PPU command above.

## 4. Run a model

### Recipe serving sanity

Use the unified [recipe sanity runner](../../scripts/ci/ppu_recipe_runner.py)
with the maintained model recipes under `tests/ppu/recipes/` and policies under
`tests/ppu/policy/models/`:

```bash
python scripts/ci/ppu_recipe_runner.py --list
python scripts/ci/ppu_recipe_runner.py --model deepseek-v4-flash --dry-run
python scripts/ci/ppu_recipe_runner.py \
  --model deepseek-v4-flash \
  --tier fast_sanity \
  --layer-mode full \
  --model-dir /path/to/local/checkpoint \
  --results-dir /tmp/recipe-sanity-dsv4
```

`--list` prints all policy slugs, target hardware, model IDs and configured
tiers (`fast_sanity` / `model_sanity`). `--dry-run` resolves and prints the
exact `vllm serve` argv and environment variables without starting a server.
`--model <slug>` automatically pairs the policy and its recipe; pass
`--recipe` and `--policy` explicitly when targeting custom files. Omit
`--model-dir` to resolve checkpoints from the configured Hugging Face cache or
pass `--assets-map` for custom asset mappings.

For each run, the runner launches `vllm serve` in a dedicated process group,
verifies `/health` and `/v1/models` readiness against a unique served-model
identity, runs the configured non-streaming and streaming chat probes (plus
GSM8K accuracy and micro-E2E throughput checks under `--tier model_sanity`),
writes `summary.json` and logs under `--results-dir`, and tears down the owned
process group on exit. Passing `fast_sanity` is a serving sanity check; it does
not replace dataset accuracy (`--tier model_sanity`) or kernel correctness
checks.

### Model verification

Follow the [quickstart](../getting_started/quickstart.md) with a checkpoint
appropriate for the available memory and supported precision. Confirm that:

- The PPU platform and intended compute backend are selected.
- Model loading and warm-up complete.
- The readiness endpoint succeeds and generation returns sensible output.
- Repeated generation and the intended context lengths complete successfully.

For MoE, quantized or multi-device workloads, repeat the check using the intended
expert backend, checkpoint layout and parallelism. A small dense-model smoke
test does not cover those paths.

## 5. Report correctness and performance

Include the exact command, checkpoint identifier and revision, dtype,
quantization, context length, device count and parallelism. For benchmarks, also
include the workload or dataset, input/output lengths, concurrency, warm-up,
throughput and latency measurements.

Useful tools include vLLM's `vllm bench --help` and the repository's
[`benchmarks/kernels`](../../benchmarks/kernels). Compare baseline and candidate
with the same software, hardware and workload. Explain the numerical reference
and tolerance used for kernel comparisons.

Report which checks passed, failed, skipped or were not run. Attach concise
logs and a minimal reproducer through the repository's issue or pull request
template; remove credentials and private model or host details before posting.

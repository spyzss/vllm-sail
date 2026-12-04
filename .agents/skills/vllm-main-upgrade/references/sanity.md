# Short model feedback loop

Use `scripts/ci/ppu_recipe_runner.py` from the repository root in the selected
runtime environment. Model serving configurations and sanity policies are
maintained together under `tests/ppu/recipes/` and `tests/ppu/policy/models/`.

```bash
python scripts/ci/ppu_recipe_runner.py --list
python scripts/ci/ppu_recipe_runner.py --model deepseek-v4-flash --dry-run
python scripts/ci/ppu_recipe_runner.py \
  --model deepseek-v4-flash \
  --tier fast_sanity \
  --layer-mode full \
  --model-dir /path/to/checkpoint \
  --results-dir /absolute/new-attempt-directory
```

- Use `--list` to inspect available model slugs, target hardware and supported
  tiers (`fast_sanity`, `model_sanity`).
- Use `--dry-run` to inspect the exact resolved `vllm serve` argv, environment
  variables and `config_digest` before launching.
- Pass `--model-dir` (or `--assets-map`) to bind an explicit local checkpoint
  path; do not silently substitute a different model or precision.
- Run models sequentially on idle devices and retain the `results-dir` logs and
  `summary.json` for each attempt.
- Passing `fast_sanity` is a short serving feedback loop; it does not replace
  `--tier model_sanity` (GSM8K accuracy + micro-E2E), wheel provenance
  verification or kernel correctness checks under [acceptance.md](acceptance.md)
  and [evidence-policy.md](evidence-policy.md).

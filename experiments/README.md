# Experiment registry

Run entry points from the repository root. Configurations are complete and portable; their paths are resolved relative to the YAML file.

| Experiment | Status | Configuration | Question / historical anchor |
|---|---|---|---|
| `baseline` | Configured; historical reference only | `configs/experiments/baseline.yaml` | Recreate the clean three-class, max-pooled VideoMAE setup associated with `original_studio_run_20260330_193632`. The recorded historical metrics are not results from this rewritten code. |
| `boundaryvar` | Implemented; development only, no scientific results yet | `configs/experiments/boundaryvar.yaml` | Does candidate-set supervision of severity 2/4 improve severity-2 joint candidate NLL over matched 50/50 soft targets without degrading clean-cohort performance? Between is eval-only. |

Commands:

```bash
uv run python experiments/train.py --config configs/experiments/baseline.yaml
uv run python experiments/evaluate.py --config configs/experiments/baseline.yaml --split valid
```

BoundaryVAR development workflow:

```bash
uv run python experiments/build_manifests.py \
  --config configs/experiments/baseline.yaml \
  --output-dir artifacts/manifests/boundary_var

uv run python experiments/cache_features.py \
  --config configs/default.yaml \
  --manifest artifacts/manifests/boundary_var/train.jsonl \
  --output-dir artifacts/features --device cpu
uv run python experiments/cache_features.py \
  --config configs/default.yaml \
  --manifest artifacts/manifests/boundary_var/validation.jsonl \
  --output-dir artifacts/features --device cpu

uv run python experiments/run_boundary_study.py --output-dir artifacts/runs
```

The study runs candidate, soft, hard, and clean-only heads with seeds 42, 43, and 44. It uses a fixed match-disjoint training fit/calibration partition and selects every checkpoint by raw validation severity-2 joint candidate NLL. It has no test option.

Compare explicit runs and analyze one selected checkpoint:

```bash
uv run python experiments/compare_boundary.py \
  --run path/to/candidate-run --run path/to/soft-run \
  --output artifacts/comparisons/boundaryvar-smoke

uv run python experiments/analyze_views.py \
  --run path/to/candidate-run \
  --validation-cache artifacts/features/validation.npz \
  --output-dir artifacts/view-analysis/candidate-seed-42
```

Do not compare automatically discovered latest runs or present smoke/limited caches as scientific evidence. Test features and test predictions remain locked until the protocol and final methods are frozen.

Register an experiment before a scientific run with its hypothesis, changed factor, cohort, seed plan, and validation-only selection rule. Do not add smoke outputs to the scientific registry or compare automatically discovered latest runs.

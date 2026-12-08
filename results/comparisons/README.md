# Selected comparison tables

Keep small, deliberately selected `.csv`, `.json`, and `.md` comparison tables here when they document a reported result. Each table should name its cohort, selection date or protocol, and exact run directories in the surrounding research record. The rows are normalized from explicit training `run.json` and evaluation `metrics.json`/`source.json` records; missing historical fields remain empty rather than being inferred from timestamps.

Do not treat these tables as an artifact store. Checkpoints, resolved configs with machine-specific absolute paths, predictions, embeddings, clips, and complete run directories belong under ignored `artifacts/` storage. `experiments/compare.py` never discovers or selects the latest run automatically.

Example:

```bash
uv run python experiments/compare.py \
  --run artifacts/runs/baseline/seed-42/RUN_ID \
  --run artifacts/evaluations/baseline/valid/RUN_ID \
  --output results/comparisons/baseline-validation
```

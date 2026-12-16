# Selected comparison tables

Keep small, deliberately selected `.csv`, `.json`, and `.md` comparison tables here when they document a reported result. Each table should name its cohort, selection date or protocol, and exact run directories in the surrounding research record. The rows are normalized from explicit training `run.json` and evaluation `metrics.json`/`source.json` records; missing historical fields remain empty rather than being inferred from timestamps.

Do not treat these tables as an artifact store. Checkpoints, resolved configs with machine-specific absolute paths, predictions, embeddings, clips, and complete run directories belong under ignored `artifacts/` storage. `experiments/compare.py` never discovers or selects the latest run automatically.

## Canonical validation summary

`validation-summary.csv` is a compact public research-preview selection from `docs/research/evidence.md`; the evidence document remains the canonical numerical and status source. The CSV contains validation development evidence only and has no test rows.

Columns have the following meanings:

- `experiment` and `comparison`: registered study and method-minus-baseline contrast.
- `cohort`: validation cohort and support where included in the selected canonical summary.
- `metric`: severity-2 joint candidate NLL or clean joint-error AURC; lower is better for both.
- `baseline` and `method`: canonical arm values when available. `NA` means the row carries a canonical mean paired delta without aggregate arm means.
- `delta`: method minus baseline.
- `interval`: paired match-cluster interval, labelled as 95% or 97.5% Bonferroni-adjusted.
- `decision`: study decision and any safety/promotion limitation.
- `artifact_path`: definitive local study or report reference. These artifacts are not bundled in a fresh clone and must be regenerated or otherwise supplied under the applicable terms.

The summary contains numerical tables only. It does not include predictions, feature caches, checkpoints, clips, raw or derived StatsBomb annotations, credentials, or machine-specific configuration.

Example of generating a separate explicit-run comparison:

```bash
uv run python experiments/compare.py \
  --run artifacts/runs/baseline/seed-42/RUN_ID \
  --run artifacts/evaluations/baseline/valid/RUN_ID \
  --output results/comparisons/baseline-validation
```

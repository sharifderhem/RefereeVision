# RefereeVision

**Multi-view intelligence for football referee decision support.**

RefereeVision combines reproducible research on multi-view foul classification with a production-quality inference path for human-in-the-loop review. The current model classifies supplied action clips with SoccerNet MVFouls and a shared VideoMAE backbone. It does not detect events in full matches, no API is implemented yet, and no real-time claim has been benchmarked.

Each action contains one or more camera clips. The model encodes every clip, pools the view features, and predicts one of three classes:

| ID | Class | Annotation mapping |
|---|---|---|
| 0 | No Offence | `Offence = No offence` |
| 1 | Offence - No Card | `Offence = Offence`, `Severity = 1.0` |
| 2 | Offence - Card | `Severity = 3.0` or `5.0`; yellow and red cards are merged |

Actions labelled `Between`, intermediate severity values `2.0` and `4.0`, unlabelled actions, and actions without local clips are excluded from this clean cohort. This preserves the unambiguous three-class setup used by the latest original training run. The excluded values are boundary cases for the proposed BoundaryVAR research, not examples to silently discard when comparing dataset sizes.

## Project layout

```text
configs/default.yaml            Preserved default CLI configuration
configs/experiments/           Complete, named experiment configurations
src/football_referee/         Reusable model, preprocessing, training, evaluation, and reporting core
experiments/                  Thin train/evaluate entry points and explicit-run comparison
apps/api/                     Planned future FastAPI adapter; not implemented
results/comparisons/          Selected small, versionable result tables
artifacts/                    Run outputs, caches, and bulky files (not versioned)
docs/research-roadmap.md       BoundaryVAR proposal and alternatives
docs/production-roadmap.md     Staged human-review and inference-service plan
AGENTS.md                      Dual-track operational and research rules
.agents/skills/football-research/SKILL.md
                                Project research protocol
original_studio/               Read-only Lightning.ai source, data, and checkpoints
pyproject.toml                 Package and dependency definitions
uv.lock                        Locked dependency versions
```

The default configuration reads the sole dataset copy from `original_studio/Data/SoccerNet/mvfouls` and the baseline checkpoint from `original_studio/checkpoints/final_model`. Never duplicate clips or modify anything under `original_studio/`. Paths in a YAML file are resolved relative to that file, so run commands from this project root. Absolute paths in a run's `resolved_config.yaml` are provenance evidence, not a portable configuration.

## Setup and data audit

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
uv run football-referee audit-data
```

The expected clean-cohort counts are **2,340 training, 325 validation, and 248 test actions**.

### Downloading a separate copy

The default `download-data` configuration points into the preserved tree and is intentionally unsafe. The command refuses any destination inside an `original_studio` path. A new download requires explicit approval, a separate configuration, and a destination outside `original_studio/`; do not edit `configs/default.yaml` for this purpose.

After creating that separate configuration and receiving approval:

```bash
uv sync --extra data
uv run football-referee --config path/to/separate-download.yaml download-data
```

Provide the SoccerNet password through the `SOCCERNET_PASSWORD` environment variable rather than storing it in YAML or shell history.

## Evaluate the baseline

The preserved CLI remains available:

```bash
uv run football-referee evaluate
```

Useful options:

```bash
uv run football-referee evaluate --split valid --batch-size 2
uv run football-referee evaluate --limit 10 --output-dir artifacts/smoke-evaluation
uv run football-referee evaluate --checkpoint path/to/checkpoint
```

The equivalent named-experiment entry point defaults to `configs/experiments/baseline.yaml`:

```bash
uv run python experiments/evaluate.py --config configs/experiments/baseline.yaml --split valid
```

Every evaluation creates `artifacts/evaluations/<experiment_id>/<split>/<run_id>/` containing:

- `metrics.json`: aggregate and per-class metrics.
- `predictions.csv`: action IDs, view counts, actual and predicted labels, and class probabilities.
- `confusion_matrix.csv`: confusion matrix with class names.
- `resolved_config.yaml`: exact configuration used, including absolute evidence paths.
- `environment.json`: Python, dependency, operating system, and GPU details.
- `dataset.json` and `source.json`: dataset statistics plus checkpoint, experiment, seed, source-config SHA256, and code-revision provenance.

The downloaded test annotations contain 248 usable labelled clean-cohort actions. To run a final local test evaluation after all choices are frozen:

```bash
uv run football-referee evaluate --split test
```

Use the validation split for model and hyperparameter selection. Run the test split only after those choices are fixed, and report the exclusion policy because intermediate severities `2.0` and `4.0` are not part of this three-class setup.

## Train

The existing CLI command is unchanged:

```bash
uv run football-referee train
```

Or use the complete baseline experiment configuration:

```bash
uv run python experiments/train.py --config configs/experiments/baseline.yaml
```

Start from the preserved checkpoint rather than the pretrained VideoMAE backbone:

```bash
uv run football-referee train --init-checkpoint original_studio/checkpoints/final_model
```

Resume an interrupted run:

```bash
uv run football-referee train --resume-from-checkpoint artifacts/runs/default/seed-42/RUN_ID/checkpoints/checkpoint-STEP
```

A short pipeline check, not a scientific experiment:

```bash
uv run football-referee train --limit 4 --max-steps 1 --output-dir artifacts/smoke-training
```

Training defaults reproduce the latest original setup: 16 frames, 224-pixel frames, five epochs, effective batch size 16, weighted cross-entropy, max pooling over views, and balanced accuracy for checkpoint selection. Use `--init-checkpoint` only when continuing from compatible three-class weights. GPU training is strongly recommended.

Each run saves checkpoints, final model, training history, live epoch metrics, validation predictions, confusion matrix, resolved configuration, environment, and dataset statistics under:

```text
artifacts/runs/<experiment_id>/seed-<seed>/<run_id>/
```

`run.json` records experiment, seed, source-config SHA256, Git revision when available (`null` otherwise), baseline metadata, and checkpoint source. The default experiment ID is `default`; named configs can also carry an optional `experiment.baseline` reference. Microsecond-resolution UTC run IDs reduce same-second collisions.

## Compare selected runs

Pass every run explicitly. The comparison tool never auto-selects the latest directory and accepts both training `run.json` and standalone evaluation `metrics.json`/`source.json` records:

```bash
uv run python experiments/compare.py \
  --run artifacts/runs/baseline/seed-42/RUN_ID \
  --run artifacts/evaluations/baseline/valid/RUN_ID \
  --output results/comparisons/baseline-validation
```

This emits `.csv`, `.json`, and `.md` tables with experiment, seed, split, sample count, balanced accuracy, macro F1, accuracy, available per-class recalls, checkpoint/source, config hash, code revision, and run path. Missing fields in historical or minimal records remain empty. See `results/comparisons/README.md` for what belongs in version control.

## Original baseline

The preserved historical run `20260330_193632` used 2,340 training actions and 325 validation actions. Its final validation results were:

| Metric | Value |
|---|---:|
| Balanced accuracy | 0.39447 |
| Accuracy | 0.59692 |
| Macro F1 | 0.37007 |
| No Offence recall | 0.0000 |
| Offence - No Card recall | 0.8750 |
| Offence - Card recall | 0.3084 |

This is a weak baseline despite its accuracy: the model misses every No Offence action. These values are historical and have not been presented as newly reproduced results from the rewritten code. The original run records remain under `original_studio/checkpoints/`.

## Production direction

The production track begins with clip-level human review, then adds a polished multi-view demo and a future `apps/api/` FastAPI service. That service does not exist yet. When implemented, it must reuse the package's `build_model`, transforms, checkpoint configuration, calibration, and abstention logic rather than duplicate inference in an application layer.

`docs/production-roadmap.md` defines the artifact-promotion contract, health/readiness/version/prediction endpoints, upload and temporary-file protections, request IDs, timeouts, GPU backpressure, security, observability, provisional latency/memory budgets, and release gates. The package now includes experimental BoundaryVAR inference, typed review contracts, and a strict promoted-artifact loader with hash-bound calibration and abstention. These are non-application foundations: no checkpoint has been promoted, no calibrated deployment artifact exists, and API/UI work remains blocked until Stage 0 evidence is complete. Services should remain stateless unless persistence is required; SQLite and containerization should be introduced only for demonstrated implementation needs. Full-match event detection is a later research problem, and real-time claims require representative benchmarks.

[backend_skill](https://github.com/sharifderhem/backend_skill) is optional, scoped guidance for the future FastAPI boundary. It is not the project's model-research methodology, its SQLite orientation does not create a persistence requirement, and its text cannot be copied because the repository has no license.

## Research reproducibility and direction

- State a hypothesis, change one factor, use identical action cohorts, and record the complete resolved configuration and source provenance.
- Compare against the preserved baseline on validation, using multiple seeds before claiming an improvement.
- Keep validation-based model selection separate from final test evaluation.
- Report balanced accuracy, macro F1, per-class recall, and confusion matrices rather than accuracy alone; tiny classes need support counts and uncertainty intervals.
- Document the three-class label merge whenever comparing with four-class MVFouls work, and distinguish smoke checks from scientific runs.
- Follow `AGENTS.md` and `.agents/skills/football-research/SKILL.md`; register named experiments in `experiments/README.md`.

The primary research direction is **BoundaryVAR**: binary offence and conditional No Card/Yellow/Red heads produce four joint decisions. Candidate-set supervision retains severity 2 as `{No Card, Yellow}` and severity 4 as `{Yellow, Red}`. `Between` means both offence decisions are valid; it is retained for descriptive evaluation but excluded from gradient updates because its binary candidate-set loss is uninformative. A structured primary-source review (`docs/research/boundaryvar-review/`) confirms that candidate-mass NLL is an established partial-label objective. The potentially novel contribution is the integrated referee label-policy, clean/grey safety evaluation, and exhaustive view analysis—not a new loss, general calibration method, or human-review claim.

The frozen-feature pipeline includes deterministic manifests, per-view VideoMAE caches, four matched lightweight-head methods, three-seed orchestration, paired match-cluster bootstrap reports, exhaustive validation view-subset analysis, fit-only binary class weighting, and controlled mean/max view pooling. Four twelve-run validation training studies have completed. Candidate-set supervision improved severity-2 joint candidate NLL over soft targets (**0.083544 versus 0.091175**), but every candidate and soft run had zero clean No Offence recall. Whole-joint and binary-component-only class weighting each recovered some No Offence recall but caused substantial severity-2 NLL and out-of-set-error regressions, so neither variant is promoted. In the component study, candidate No Offence recall reached **0.176471**, but severity-2 NLL regressed from **0.083544 to 0.310554** and out-of-set error from **0 to 0.161290**. A separate frozen-checkpoint threshold study increased candidate No Offence recall to **0.480392** and binary balanced accuracy to **0.608466**, but severity-2 offence error rose from **0 to 0.268817**; neither binary thresholding nor gated joint decisions passed the pre-registered safety gates. In the fresh pooling study, mean and max both retained zero No Offence recall; mean reduced clean joint balanced accuracy to **0.285082** and its severity-2 NLL improvement remained uncertain, so mean pooling is rejected. A subsequent frozen 90-epoch checkpoint-selector screen found zero eligible epochs in every seed and closed that selector family without retraining. The pre-registered full-backbone adaptation study passed its T4 smoke and projected **20.594 total GPU-hours**, but Lightning stopped during the fourth run and refused restart for insufficient balance. With only three of six runs complete, its outcome is **`INCONCLUSIVE_COMPUTE`**; no adaptation performance contrast or promotion claim is available. A frozen CPU-only seed-ensemble analysis reduced clean joint-error AURC from an individual mean of **0.364458** to **0.348411** (delta **-0.016047**, paired match-cluster 95% interval **[-0.024351, -0.007469]**), supporting its selective-ranking hypothesis while leaving No Offence recall at zero. Exhaustive view analysis found consistent all-view NLL gains and promising descriptive uncertainty rankings. These are validation findings, not production, reviewer-benefit, or test claims; test remains untouched. See `experiments/README.md` for exact study IDs, commands, supports, intervals, and limitations, and `docs/research-roadmap.md` for the research protocol.

## EventMiner automatic data acquisition

RefereeVision EventMiner converts pinned StatsBomb event metadata into observed-referee-decision incident manifests without manual annotation. Its three-match pipeline pilot produced **102 foul roots and 95 supervised decisions** (83 No Card, 11 Yellow, and 1 Red), with seven ambiguous advantage records excluded. Fourteen independent source assertions and deterministic repeat exports passed. These are provider-recorded decisions, not independent foul truth; no No Offence label is inferred from missing events.

The miner is available through `experiments/mine_incidents.py` and `configs/experiments/eventminer-statsbomb.yaml`. StatsBomb terms and attribution apply, and derived artifacts remain local unless redistribution is permitted. Video synchronization and extraction are implemented only as a later rights-gated milestone; no authorized matching footage is currently registered and no generic YouTube downloader is included. See `docs/spark/2026-12-10-automated-referee-event-mining-design.md` for the label, provenance, synchronization, and export contracts.

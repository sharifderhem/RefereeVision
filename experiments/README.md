# Experiment registry and commands

Run entry points from the repository root. Configurations are complete and portable; their paths are resolved relative to the YAML file. This document owns experiment registration and reproduction commands. [Research evidence](../docs/research/evidence.md) is the sole source for numerical outcomes and current study status.

## Fresh-clone prerequisites and order

A fresh clone contains no `original_studio/`, local `data/` or `artifacts/`, feature caches, or checkpoints. Reproduction requires separately authorized assets and local compute; it is not turnkey.

1. Install the documented Python/uv prerequisites and run `uv sync`. Supply authorized SoccerNet/MVFouls data and any required pretrained weights or checkpoints separately.
2. Create local portable configurations for those assets, then run `football-referee audit-data` and check the [canonical usable-data totals](../docs/research/evidence.md#usable-mvfouls-data). Do not use a machine-specific resolved config as portable input.
3. For frozen-feature studies, use the registered order below: build manifests, cache training and validation features, run the named study, and compare explicit run or study manifests. Rebuild every required feature cache locally. Post-hoc studies additionally require their prerequisite selected checkpoints, predictions, histories, and downstream reports in dependency order, or separately supplied definitive local artifacts; features alone cannot reproduce threshold, selector, ensemble, selective-ranking, or locked-test analyses.
4. Supply a compatible checkpoint for baseline evaluation or initialization. EventMiner experiments additionally require permitted pinned StatsBomb inputs; use inventory-only inspection before any larger retrieval.

Write new outputs to explicit local artifact directories and retain their provenance. Referenced historical or definitive artifact paths are not bundled with the source release.

## Registry

| Experiment | Configuration | Purpose | Evidence |
|---|---|---|---|
| `baseline` | `configs/experiments/baseline.yaml` | Recreate the clean three-class, max-pooled VideoMAE setup associated with the preserved original run; historical metrics are not rewritten-code results. | [Historical baseline](../docs/research/evidence.md#historical-preserved-baseline) |
| `boundaryvar` | `configs/experiments/boundaryvar.yaml` | Compare candidate, 50/50 soft, hard-boundary, and clean-only supervision under matched frozen features and cohorts. | [Supervision study](../docs/research/evidence.md#initial-boundaryvar-supervision-study) |
| `boundaryvar-binary-weights` | `configs/experiments/boundaryvar-binary-weights.yaml` | Test whole-joint application of fit-only binary offence class weights against matched unweighted training. | [Whole-joint weighting](../docs/research/evidence.md#whole-joint-application-of-binary-offence-weights) |
| `boundaryvar-offence-component-weights` | `configs/experiments/boundaryvar-offence-component-weights.yaml` | Apply fit-only binary weights only to the binary offence loss, leaving conditional sanction losses unweighted. | [Component-only weighting](../docs/research/evidence.md#binary-offence-component-only-weighting) |
| `boundaryvar-operating-thresholds` | `configs/experiments/boundaryvar-operating-thresholds.yaml` | Fit clean-calibration offence thresholds on frozen checkpoints and evaluate validation decisions and descriptive selective review. | [Threshold study](../docs/research/evidence.md#post-hoc-operating-thresholds) |
| `boundaryvar-pooling` | `configs/experiments/boundaryvar-pooling.yaml` | Compare fresh max/mean pooling arms for candidate/soft supervision with matched initialization and ordering. | [Pooling study](../docs/research/evidence.md#fresh-pooling-comparison) |
| `boundaryvar-selector-feasibility` | `configs/experiments/boundaryvar-selector-feasibility.yaml` | Replay explicit candidate/max histories against the frozen clean-safety and severity-2 conjunction. | [Selector screen](../docs/research/evidence.md#checkpoint-selector-feasibility) |
| `boundaryvar-adapt` | `configs/experiments/boundaryvar-adapt.yaml` | Compare full VideoMAE adaptation with a matched frozen control under the frozen compute gate. | [Adaptation status](../docs/research/evidence.md#full-backbone-adaptation) |
| `boundaryvar-ensemble-review` | `configs/experiments/boundaryvar-ensemble-review.yaml` | Aggregate three explicit candidate/max checkpoints with equal probability weights for a fixed-checkpoint ranking analysis. | [Ensemble review](../docs/research/evidence.md#fixed-checkpoint-seed-ensemble-review) |
| `eventminer-statsbomb-pilot` | `configs/experiments/eventminer-statsbomb.yaml` | Validate automatic extraction of StatsBomb-observed referee decisions into rights-gated incident manifests. | [Metadata pilot](../docs/research/evidence.md#eventminer-metadata-pilot) |
| `eventminer-statsbomb-world-cup-2022` | `configs/experiments/eventminer-statsbomb-world-cup-2022.yaml` | Scale the pinned metadata pipeline across the World Cup 2022 cohort with per-match and automatic audits. | [World Cup scale-up](../docs/research/evidence.md#eventminer-world-cup-2022-scale-up) |
| `eventminer-statsbomb-international-tournaments` | `configs/experiments/eventminer-statsbomb-international-tournaments.yaml` | Mine all open seasons of four international tournament competitions behind an exact pre-download byte cap. | Local pipeline-validation outputs; no canonical evidence entry yet. |
| `eventminer-statsbomb-open-data-inventory` | `configs/experiments/eventminer-statsbomb-open-data-inventory.yaml` | Discover pinned all-open metadata and audit selected-cache storage without retrieving event bodies. | [All-open inventory](../docs/research/evidence.md#eventminer-all-open-pinned-inventory) |

Register an experiment before a scientific run with its hypothesis, changed factor, cohort, seed plan, and validation-only selection rule. Compare explicitly selected run directories; never auto-select the newest directory or register smoke outputs as scientific evidence.

## Baseline training, evaluation, and comparison

```bash
uv run python experiments/train.py --config configs/experiments/baseline.yaml
uv run python experiments/evaluate.py --config configs/experiments/baseline.yaml --split valid
```

Training runs are written beneath `artifacts/runs/<experiment_id>/seed-<seed>/<run_id>/`; evaluations are written beneath `artifacts/evaluations/<experiment_id>/<split>/<run_id>/`. Their records retain the resolved configuration, environment, dataset statistics, source-config SHA256, seed, checkpoint source, and code revision when available.

Compare every run explicitly. The comparison accepts training `run.json` and standalone evaluation `metrics.json`/`source.json` records:

```bash
uv run python experiments/compare.py \
  --run artifacts/runs/baseline/seed-42/RUN_ID \
  --run artifacts/evaluations/baseline/valid/RUN_ID \
  --output results/comparisons/baseline-validation
```

The comparison emits CSV, JSON, and Markdown tables with available metrics, per-class recalls, checkpoint/source, config hash, code revision, and run path. Missing fields in historical or minimal records remain empty. See `results/comparisons/README.md` for version-control policy.

## BoundaryVAR development workflow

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

## Pooling study

Run and report the pre-registered pooling study with explicit paths. The runner reads both pooling arms and the candidate/soft seed plan from the study config; the reporter requires the resulting single 12-run manifest and uses the frozen output prefix unless `--output` is supplied.

```bash
uv run python experiments/run_boundary_study.py \
  --config configs/experiments/boundaryvar-pooling.yaml
uv run python experiments/compare_pooling.py \
  --study artifacts/runs/boundaryvar-study-YYYYMMDDTHHMMSSffffffZ/study_manifest.json
```

Each run records its pooling, initial-parameter hash, batch-order fingerprint, selected `predictions.csv`, and final-epoch `final_predictions.csv`. The comparison writes selected and final-sensitivity reports, paired/bootstrap CSVs, and an artifact hash manifest. Scientific bootstrap settings cannot be overridden. For pipeline validation only, use smoke-labelled training overrides and report with `--smoke --resamples 32 --output artifacts/smoke/comparisons/boundaryvar-pooling`.

## Matched class-weighting comparisons

```bash
uv run python experiments/compare_weighting.py \
  --unweighted-study artifacts/lightning/boundaryvar-study-20261208T212333925832Z/study_manifest.json \
  --weighted-study artifacts/runs/boundaryvar-study-20261209T103734289887Z/study_manifest.json \
  --output artifacts/comparisons/boundaryvar-binary-weights \
  --resamples 5000 --bootstrap-seed 20261209
```

The offence-component study used the same runner without overrides on Lightning, with explicit remote cache paths. Reproduce its comparison from the downloaded artifacts:

```bash
uv run python experiments/compare_weighting.py \
  --unweighted-study artifacts/lightning/boundaryvar-study-20261208T212333925832Z/study_manifest.json \
  --weighted-study artifacts/lightning/offence-component/boundaryvar-study-20261210T173642525734Z/study_manifest.json \
  --output artifacts/comparisons/boundaryvar-offence-component-weights \
  --weighting-mode binary_offence_component \
  --resamples 5000 --bootstrap-seed 20261210
```

## Operating thresholds and selector replay

Run the frozen operating-point study from the repository root. It has no scientific overrides or test option, and it must run in the original Lightning environment to satisfy the exact probability-reproduction gate:

```bash
uv run python experiments/run_threshold_study.py \
  --config configs/experiments/boundaryvar-operating-thresholds.yaml
```

Replay the frozen selector-feasibility screen without training, inference, test access, or scientific overrides. The command verifies every frozen input hash before reading histories and creates a unique report directory below `artifacts/selector-feasibility/`:

```bash
uv run python experiments/run_selector_feasibility.py
```

## BoundaryVAR-Adapt compute gate and study

Validate the immutable protocol, then run the full-cohort labelled smoke on one T4. Smoke outcomes are sealed pipeline-validation artifacts and cannot be reused as scientific runs:

```bash
uv run python experiments/run_boundary_adapt.py validate-config
uv run python experiments/run_boundary_adapt.py smoke
```

A successful smoke writes `artifacts/smoke/boundaryvar-adapt-RUN_ID/compute_approval.json`. Launch all six runs only with that explicit hash-bound approval:

```bash
uv run python experiments/run_boundary_adapt.py run \
  --compute-approval artifacts/smoke/boundaryvar-adapt-RUN_ID/compute_approval.json
```

The runner executes frozen/adapted pairs for seeds 42, 43, and 44 without early outcome inspection, then writes the frozen selected-checkpoint and final-epoch reports. A failed two-hour smoke or projected/actual 48-T4-hour cap produces `INCONCLUSIVE_COMPUTE`; it does not authorize a reduced study. Resume only an explicitly interrupted study with the same approval:

```bash
uv run python experiments/run_boundary_adapt.py run \
  --compute-approval artifacts/smoke/boundaryvar-adapt-RUN_ID/compute_approval.json \
  --resume-study artifacts/runs/boundaryvar-adapt-study-RUN_ID
```

To replay the complete comparison independently, pass an explicit terminal study manifest:

```bash
uv run python experiments/compare_boundary_adapt.py \
  --study artifacts/runs/boundaryvar-adapt-study-RUN_ID/study_manifest.json
```

The reporter audits all six fresh runs, shared initialization/order/dropout, checkpoint reproduction, complete predictions, and compute evidence before computing 10,000-resample paired match-cluster intervals and all frozen gates. Incomplete execution or audits suppress performance contrasts. Neither entry point accepts test arguments.

## BoundaryVAR-Ensemble Review

Validate the immutable protocol, then run the CPU-only pre-outcome audit. It verifies all explicit input hashes, nonconsecutive action-ID alignment, cache identity, supports, saved metrics, and checkpoint replay without computing ensemble outcomes:

```bash
uv run python experiments/run_ensemble_review.py validate-config
uv run python experiments/run_ensemble_review.py audit
```

A separate independent reviewer must approve the passed audit in a JSON record bound to the exact protocol, audit, artifact-manifest, and combined-input hashes. Only then can the frozen analysis run:

```bash
uv run python experiments/run_ensemble_review.py run \
  --audit artifacts/ensemble-review/boundaryvar-ensemble-review-audit-RUN_ID \
  --approval artifacts/ensemble-review/approvals/APPROVAL.json
```

There are no scientific overrides or test arguments. The audit uses replay probabilities only for numerical verification; every scientific result uses the hash-pinned saved float64 predictions. The report exports complete confidence-tie-group curves, 10,000 paired match-cluster bootstrap replicates, all safety metrics, and provenance. The recorded pre-outcome amendments correct only the action-ID schema and local CPU replay tolerances; they do not alter scientific probabilities, outcomes, hypotheses, or decision rules.

## BoundaryVAR Selective-Ranking Review

Validate the frozen co-primary protocol, then run the CPU-only pre-outcome audit. The audit checks all saved ensemble/view-analysis hashes, cohort and subset alignment, checkpoint/cache provenance, full-view reproduction, legacy per-seed JS/SI scalars, and synthetic implementation cases without computing new ensemble scores, errors, curves, AURCs, contrasts, or bootstrap outcomes:

```bash
uv run python experiments/run_selective_ranking_review.py validate-config
uv run python experiments/run_selective_ranking_review.py audit
```

A separate independent reviewer must approve the passed audit with bindings to the exact config, audit, artifact-manifest, combined-input, and implementation-source hashes. Only then can the frozen analysis run:

```bash
uv run python experiments/run_selective_ranking_review.py run \
  --audit artifacts/selective-ranking-review/boundaryvar-selective-ranking-review-audit-RUN_ID \
  --approval artifacts/selective-ranking-review/approvals/APPROVAL.json
```

There are no scientific overrides or test arguments. The analysis retains complete uncertainty-tie groups, uses 10,000 paired clean-match cluster bootstrap replicates with 97.5% Bonferroni-adjusted percentile intervals, and keeps severity-2/4 and all other secondary endpoints descriptive.

## BoundaryVAR Direct-Joint paired study

Validate the frozen six-run protocol, then create the pre-outcome cache/label audit and all three paired initialization packages. These commands perform no scientific training or selection:

```bash
uv run python experiments/run_direct_joint.py validate-config
uv run python experiments/run_direct_joint.py audit
```

Run the separately labelled synthetic pipeline smoke against the explicit passed audit:

```bash
uv run python experiments/run_direct_joint.py smoke \
  --audit artifacts/direct-joint/boundaryvar-direct-joint-audit-RUN_ID
```

Scientific training requires a separate independent approval outside the audit and smoke directories, bound to the config, implementation, inputs, environment, initialization packages, audit manifest, and passed smoke. The run trains control then direct for seeds 42, 43, and 44 without computing or printing cross-arm contrasts:

```bash
uv run python experiments/run_direct_joint.py run \
  --audit artifacts/direct-joint/boundaryvar-direct-joint-audit-RUN_ID \
  --smoke artifacts/smoke/boundaryvar-direct-joint-smoke-RUN_ID \
  --approval artifacts/direct-joint/approvals/APPROVAL.json
```

Report only an explicitly completed six-run study. The reporter audits selected-checkpoint reloads and uses saved float64 predictions for all scientific outcomes and the frozen bootstrap. Use `--repeat-of` with a new `--output` directory for the deterministic reporting repeat:

```bash
uv run python experiments/run_direct_joint.py report \
  --study artifacts/runs/boundaryvar-direct-joint-study-RUN_ID
```

No command accepts test arguments. Audit and smoke outputs are pipeline-validation artifacts and cannot support performance claims.

## BoundaryVAR scalar-content View-Attention paired study

Validate the frozen six-run protocol, then create the pre-outcome cache/candidate audit and three zero-scorer initialization packages. These commands perform no scientific training or selection:

```bash
uv run python experiments/run_view_attention.py validate-config
uv run python experiments/run_view_attention.py audit
```

Run the separately labelled synthetic attention/mask/export smoke against the explicit passed audit:

```bash
uv run python experiments/run_view_attention.py smoke \
  --audit artifacts/view-attention/boundaryvar-view-attention-audit-RUN_ID
```

Scientific training requires independent approval outside the audit and smoke directories, bound to the config, implementation/dependencies, inputs, environment, initialization packages, audit manifest, and passed smoke. The run executes max then attention for seeds 42, 43, and 44 without computing or printing cross-arm contrasts:

```bash
uv run python experiments/run_view_attention.py run \
  --audit artifacts/view-attention/boundaryvar-view-attention-audit-RUN_ID \
  --smoke artifacts/smoke/boundaryvar-view-attention-smoke-RUN_ID \
  --approval artifacts/view-attention/approvals/APPROVAL.json
```

Report only an explicitly completed six-run study. The reporter audits selected-checkpoint predictions and attention-weight replay and uses saved float64 artifacts for all outcomes and the frozen bootstrap. Use `--repeat-of` with a new `--output` directory for deterministic reporting verification:

```bash
uv run python experiments/run_view_attention.py report \
  --study artifacts/runs/boundaryvar-view-attention-study-RUN_ID
```

No command accepts test arguments. Attention weights are descriptive model-routing outputs, not causal-importance estimates or camera recommendations.

## BoundaryVAR Direct-Joint fit-only weighting study

Validate the frozen six-run protocol, then create the pre-outcome cache/weight audit, exact `class_weights.json`, and three shared direct-model initialization packages. These commands perform no scientific training or selection:

```bash
uv run python experiments/run_direct_joint_weighting.py validate-config
uv run python experiments/run_direct_joint_weighting.py audit
```

Run the separately labelled synthetic weighted-loss/mask/export smoke against the explicit passed audit:

```bash
uv run python experiments/run_direct_joint_weighting.py smoke \
  --audit artifacts/direct-joint-weights/boundaryvar-direct-joint-weights-audit-RUN_ID
```

Scientific training requires independent approval outside the audit and smoke directories, bound to the config, implementation/dependencies, inputs, environment, class-weight artifact, initialization packages, audit manifest, and passed smoke. The run executes unweighted control then weighted for seeds 42, 43, and 44 without computing or printing cross-arm contrasts:

```bash
uv run python experiments/run_direct_joint_weighting.py run \
  --audit artifacts/direct-joint-weights/boundaryvar-direct-joint-weights-audit-RUN_ID \
  --smoke artifacts/smoke/boundaryvar-direct-joint-weights-smoke-RUN_ID \
  --approval artifacts/direct-joint-weights/approvals/APPROVAL.json
```

Report only an explicitly completed six-run study. The reporter audits selected-checkpoint replay and uses saved float64 predictions for all outcomes and the frozen unweighted bootstrap. Use `--repeat-of` with a new `--output` directory for deterministic reporting verification:

```bash
uv run python experiments/run_direct_joint_weighting.py report \
  --study artifacts/runs/boundaryvar-direct-joint-weights-study-RUN_ID
```

No command accepts test arguments. Weights are fit-only normalized inverse-frequency action weights; no cap, strength tuning, validation weighting, or sweep is permitted.

## BoundaryVAR locked-test sealed evaluation

Validate the frozen pre-test protocol, then run the metadata/raw-file audit and six validation-only checkpoint replays. The audit does not create a test cache or compute test features, predictions, metrics, or outcomes:

```bash
uv run python experiments/run_locked_test_evaluation.py validate-config
uv run python experiments/run_locked_test_evaluation.py audit
```

Run the full synthetic non-test cache/inference/ensemble/bootstrap/one-shot/report smoke against the explicit passed audit:

```bash
uv run python experiments/run_locked_test_evaluation.py smoke \
  --audit artifacts/locked-test/boundaryvar-locked-test-audit-RUN_ID
```

The single sealed evaluation requires independent approval bound to the config, implementation/dependencies, inputs, environment, raw-file registry, extraction recipe, audit, and passed smoke. It requires an explicit new output and refuses training, calibration, selection, checkpoint overrides, limits, resume, and device changes:

```bash
uv run python experiments/run_locked_test_evaluation.py evaluate \
  --audit artifacts/locked-test/boundaryvar-locked-test-audit-RUN_ID \
  --smoke artifacts/smoke/boundaryvar-locked-test-smoke-RUN_ID \
  --approval artifacts/locked-test/approvals/APPROVAL.json \
  --output artifacts/locked-test/evaluations/NEW_SEALED_EVALUATION
```

After sealing, verification is hash-only and does not rerun cache extraction, models, metrics, or bootstrap:

```bash
uv run python experiments/run_locked_test_evaluation.py verify \
  --output artifacts/locked-test/evaluations/SEALED_EVALUATION
```

## EventMiner metadata pilot

EventMiner records StatsBomb's observed referee decisions under the label and rights contracts in the [dated design specification](../docs/spark/2026-12-10-automated-referee-event-mining-design.md). Its cache and outputs are local-only rights-gated artifacts. See canonical evidence for the [original pilot](../docs/research/evidence.md#eventminer-metadata-pilot) and [World Cup 2022 scale-up](../docs/research/evidence.md#eventminer-world-cup-2022-scale-up).

### Original pilot and cached regression

The three-match pilot requires the independently derived `configs/eventminer_pilot_assertions.json`. That UUID-keyed source-fact fixture is kept local and is not redistributed while its status under the StatsBomb terms is unresolved; the pilot must not run without it. Once present locally, run from the repository root:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb.yaml \
  --output-dir artifacts/eventminer/statsbomb-pilot
```

Run the fixed pilot regression separately from the local pinned cache:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb.yaml \
  --output-dir artifacts/eventminer/statsbomb-pilot-regression \
  --offline
```

### World Cup 2022 scale-up

Run the online retrieval and export:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb-world-cup-2022.yaml \
  --output-dir artifacts/eventminer/statsbomb-world-cup-2022-final-r1
```

Run the deterministic repeat from the local pinned cache:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb-world-cup-2022.yaml \
  --output-dir artifacts/eventminer/statsbomb-world-cup-2022-final-r2 \
  --offline
```

Every command refuses a nonempty final output directory and builds its export through staging. Use fresh output directories for later independent repeats.

For deterministic comparison, `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json` must be byte-identical across output directories. For provenance, defer to each output's `provenance.canonicalization.run_specific_fields` declaration and remove those declared fields before canonical JSON comparison. The current declaration covers `created_at`, `output_path`, `durations`, `cache_mode`, and per-match `processing_seconds`; do not substitute the stale hard-coded two-field rule. Input hashes, source revisions, configuration identity, and scientific fields must remain identical.

### International tournaments

Audit exact coverage and remaining event bytes before retrieval. The configuration selects every open season of FIFA World Cup (43), UEFA Euro (55), Women's World Cup (72), and Copa America (223), and refuses event retrieval when the remaining payload exceeds 2 GiB:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb-international-tournaments.yaml \
  --inventory-only \
  --output-dir artifacts/eventminer/statsbomb-international-tournaments-inventory
```

After confirming that the inventory is within the cap, run the authorized online retrieval and a fresh offline repeat:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb-international-tournaments.yaml \
  --output-dir artifacts/eventminer/statsbomb-international-tournaments-final-r1

uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb-international-tournaments.yaml \
  --output-dir artifacts/eventminer/statsbomb-international-tournaments-final-r2 \
  --offline
```

### All-open pinned inventory

Run the inventory-only discovery and storage audit:

```bash
uv run python experiments/mine_incidents.py --config configs/experiments/eventminer-statsbomb-open-data-inventory.yaml --inventory-only
```

`--offline` works only after the required metadata and tree documents are cached. Normal all-open mining fails before retrieval and directs the user to this inventory-only command. Inventory-only operation does not launch a full event download.

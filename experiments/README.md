# Experiment registry

Run entry points from the repository root. Configurations are complete and portable; their paths are resolved relative to the YAML file.

| Experiment | Status | Configuration | Question / historical anchor |
|---|---|---|---|
| `baseline` | Configured; historical reference only | `configs/experiments/baseline.yaml` | Recreate the clean three-class, max-pooled VideoMAE setup associated with `original_studio_run_20260330_193632`. The recorded historical metrics are not results from this rewritten code. |
| `boundaryvar` | Twelve-run validation study completed; test locked | `configs/experiments/boundaryvar.yaml` | Candidate-set supervision improved severity-2 joint candidate NLL over matched soft targets, but the clean No Offence safety requirement failed. Between remained eval-only. |
| `boundaryvar-binary-weights` | Twelve-run paired validation study completed; variant not promoted; test locked | `configs/experiments/boundaryvar-binary-weights.yaml` | Tested fit-only binary offence class weighting against matched unweighted training with identical cohorts, targets, 30-epoch budget, seeds 42/43/44, and checkpoint selection. No Offence recall improved, but severity-2 NLL and out-of-set error regressed sharply. |
| `boundaryvar-offence-component-weights` | Twelve-run paired validation study completed; correction rejected; test locked | `configs/experiments/boundaryvar-offence-component-weights.yaml` | Applied fit-only binary weights only to the binary offence loss, leaving conditional sanction losses unweighted. Candidate No Offence recall improved, but substantial severity-2 NLL and out-of-set regressions failed the pre-registered promotion gates. |
| `boundaryvar-operating-thresholds` | Six-checkpoint post-hoc validation study completed; binary and gated-joint promotion rejected; test locked | `configs/experiments/boundaryvar-operating-thresholds.yaml` | Fit one clean-calibration binary offence threshold per frozen candidate/soft checkpoint, then evaluate validation decisions and descriptive selective review without changing probabilities. Candidate promotion gates and 5,000-resample match-cluster intervals are frozen before validation threshold outcomes. |
| `boundaryvar-pooling` | Twelve-run factorial validation study completed; mean pooling rejected; test locked | `configs/experiments/boundaryvar-pooling.yaml` | Trained fresh max/mean pooling arms for candidate/soft supervision with seeds 42/43/44 under revision `5ccb239`. Candidate mean-minus-max was primary; historical max runs remained context only. Both pooling arms had zero No Offence recall, and mean failed clean joint and severity-2 non-regression gates. |
| `boundaryvar-selector-feasibility` | Ninety-epoch history replay completed; STOP; selector family closed; test locked | `configs/experiments/boundaryvar-selector-feasibility.yaml` | Screened all 90 epochs from three explicit candidate/max histories against a frozen clean-safety and severity-2 conjunction. Every seed had zero eligible epochs, so no fallback, fresh-seed confirmation, checkpoint promotion, or further selector search occurred. |
| `boundaryvar-adapt` | Six-run study attempted; `INCONCLUSIVE_COMPUTE` after three completed runs; test locked | `configs/experiments/boundaryvar-adapt.yaml` | Full VideoMAE adaptation versus fresh frozen control under candidate supervision, seeds 42/43/44, identical 1,144 updates, head initialization/order/dropout, and raw severity-2 selection. The T4 smoke passed and projected 20.594 total GPU-hours, but Lightning stopped during adapted seed 43 and refused restart for insufficient balance. No performance contrasts or model decision are available. |
| `boundaryvar-ensemble-review` | CPU validation analysis completed twice deterministically; primary hypothesis supported; no promotion; test locked | `configs/experiments/boundaryvar-ensemble-review.yaml` | Aggregated the three completed candidate/max selected checkpoints with equal probability weights. Ensemble maximum-confidence ranking reduced clean joint-error AURC by 0.016047 relative to the equal individual mean; paired match-cluster 95% interval [-0.024351, -0.007469]. Zero No Offence recall persists. |
| `eventminer-statsbomb-pilot` | Metadata pipeline validation completed; video blocked pending authorized footage | `configs/experiments/eventminer-statsbomb.yaml` | Automatically mine StatsBomb-recorded referee decisions into rights-gated incident manifests. Three matches produced 102 roots and 95 supervised decisions; all 14 independent source assertions passed. This is not model-performance evidence. |
| `eventminer-statsbomb` | Pipeline-validation-only metadata experiment; no scientific performance claim | `configs/experiments/eventminer-statsbomb.yaml` | Audit pinned StatsBomb observed referee decisions, sanctions, timing, exclusions, and provenance without model training or MVFouls test access. |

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

Run and report the pre-registered pooling study with explicit paths. The runner reads both pooling arms and the candidate/soft seed plan from the study config; the reporter requires the resulting single 12-run manifest and uses the frozen output prefix unless `--output` is supplied.

```bash
uv run python experiments/run_boundary_study.py \
  --config configs/experiments/boundaryvar-pooling.yaml
uv run python experiments/compare_pooling.py \
  --study artifacts/runs/boundaryvar-study-YYYYMMDDTHHMMSSffffffZ/study_manifest.json
```

Each run records its pooling, initial-parameter hash, batch-order fingerprint, selected `predictions.csv`, and final-epoch `final_predictions.csv`. The comparison writes selected and final-sensitivity reports, paired/bootstrap CSVs, and an artifact hash manifest. Scientific bootstrap settings cannot be overridden. For pipeline validation only, use smoke-labelled training overrides and report with `--smoke --resamples 32 --output artifacts/smoke/comparisons/boundaryvar-pooling`.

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

Compare the matched class-weighting studies through their explicit study manifests:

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

## Completed validation evidence

The initial `boundaryvar-study-20261208T212333925832Z` completed all four methods with seeds 42/43/44. Candidate-set supervision reached mean severity-2 joint candidate NLL **0.083544**, versus **0.091175** for soft targets; the paired match-cluster 95% interval for the candidate-minus-soft difference was **[-0.010393, -0.004692]** over 62 actions from 35 matches. However, clean No Offence recall was zero in every candidate and soft run, so the clean safety hypothesis did not hold.

The exhaustive view analysis produced 1,938 correlated subset predictions per run for each of the six candidate/soft runs and reproduced their full-view predictions. All available views had lower NLL than mean single-view and leave-one-out subsets in every scored cohort and seed. Subset instability and raw confidence showed descriptive selective-prediction promise; no view-effect significance or causal camera claim is made.

The paired class-weighting study `boundaryvar-study-20261209T103734289887Z` passed all 12-pair compatibility audits. For candidate supervision, weighting increased mean clean binary No Offence recall from **0 to 0.156863**, but binary balanced accuracy changed only from **0.500000 to 0.524021** and its 95% match-cluster interval for the delta crossed zero. Mean severity-2 NLL regressed from **0.083544 to 0.303815**, and out-of-set error rose from **0 to 0.166667**. Similar boundary regressions occurred for the other methods. The weighted variant is therefore not promoted. Full reports are under `artifacts/comparisons/`; all results are validation-only and test remains untouched.

The follow-up offence-component study `boundaryvar-study-20261210T173642525734Z` completed all 12 matched non-smoke runs and passed the same provenance, cache, split, selection, and prediction-alignment audits. For candidate supervision, clean binary No Offence recall improved from **0 to 0.176471**, binary balanced accuracy from **0.500000 to 0.530962**, joint balanced accuracy from **0.298948 to 0.306610**, and joint macro F1 from **0.278689 to 0.290000**. However, severity-2 NLL regressed from **0.083544 to 0.310554** (delta 95% interval **[0.177687, 0.282106]**), and out-of-set error increased from **0 to 0.161290** (delta 95% interval **[0.090476, 0.241935]**). The pre-registered severity gates failed, so this correction is **rejected** and does not proceed to calibration. The full report is `artifacts/comparisons/boundaryvar-offence-component-weights.md`; all 24 bootstrap intervals used 5,000 valid resamples. Test remains untouched.

The post-hoc `boundaryvar-operating-thresholds-20261210T190949246396Z` study froze six clean-calibration thresholds before validation access and exactly reproduced every saved probability and candidate NLL in the original Lightning environment. For candidate supervision, fitted thresholds increased clean binary No Offence recall from **0 to 0.480392** and balanced accuracy from **0.500000 to 0.608466**; the paired 95% match-cluster interval for balanced-accuracy improvement was **[0.052390, 0.160438]**. Clean joint balanced accuracy and macro F1 also increased. However, severity-2 binary offence and gated-joint out-of-set errors both increased from **0 to 0.268817**, with a 95% interval of **[0.179478, 0.358984]**; these are identical by construction under the coherent gate, not independent findings. The frozen severity guardrail failed, so neither binary thresholding nor the gated joint rule is promoted. This is a decision-rule trade-off, not improved probability quality: candidate NLL remained unchanged by construction. Selective-review curves are descriptive exports only and do not establish reviewer benefit. See `artifacts/thresholds/boundaryvar-operating-thresholds-20261210T190949246396Z/report.md`; test remains locked.

The factorial pooling study `boundaryvar-study-20261211T182810083325Z` completed all 12 fresh scientific runs under revision `5ccb2391b66c312e70b112e4d787e2e3f0d1a822`. Every method/seed pooling pair had identical initial parameter hashes and batch-order fingerprints, and every selected/final checkpoint reproduced its saved probabilities. For candidate supervision, mean versus max pooling retained clean binary and joint No Offence recall of **0** and binary balanced accuracy of **0.5**. Clean joint balanced accuracy changed from **0.298948 to 0.285082**, macro F1 from **0.278689 to 0.265379**, and severity-2 NLL from **0.083544 to 0.082377**; the NLL delta interval **[-0.009304, 0.006681]** failed the frozen non-regression requirement. Both severity-2 decision errors stayed zero. Nine of 16 candidate gate checks failed, so mean pooling is **rejected**. All 45 selected and 45 final-epoch bootstrap contrasts used 10,000 valid resamples. Final-epoch No Offence recall and severity trade-offs are sensitivity evidence only and cannot reverse the decision. Fresh max selected metrics reproduced the December 8 max records to stored precision as secondary computational context. The full report is `artifacts/lightning/pooling/comparison/report.md`; test remains untouched.

The selector-feasibility replay `boundaryvar-selector-feasibility-20261211T204144544392Z` audited all three explicit candidate/max histories and all 90 epoch records successfully. Seeds 42/43/44 each had **zero eligible epochs** under the frozen conjunction and **0.01** severity-2 NLL allowance. The decision is **STOP**: the selector family is closed without retraining, fallback, alternative epochs, or cross-fitted confirmation. The pre-replay schema amendment is recorded with original/amended hashes; eight unavailable fields remain `NA` and unmeasured, and no uncertainty or promotion claim is made. The complete report is `artifacts/selector-feasibility/boundaryvar-selector-feasibility-20261211T204144544392Z/report.md`; test remains untouched.

The adaptation smoke `boundaryvar-adapt-20261212T100158102579Z` passed all full-cohort parity, masking, gradient, checkpoint/reload, pairing, and compute checks under revision `3046a1d`. It used **0.897358 T4-hours**, observed **1.81 GiB** peak adapted GPU memory, and projected **20.594004 total T4-hours** including six runs and 15% contingency. Scientific study `boundaryvar-adapt-study-20261212T110022633498Z` completed frozen/42, adapted/42, and frozen/43. Lightning stopped during adapted/43; the T4 restart was refused for insufficient balance, leaving adapted/43 and both seed-44 runs incomplete. The conservative recorded allocation proxy was **9.739947 hours**, below the 48-hour cap. The independently verified outcome is **`INCONCLUSIVE_COMPUTE`**: paired/bootstrap CSVs are empty, all 16 gates are incomplete, and no performance contrast or adaptation decision is reported. The final manifest and report hashes were verified after download. See `artifacts/lightning/adaptation/comparison/report.md`; test remains untouched.

The ensemble review `boundaryvar-ensemble-review-20261212T220712840488Z` passed its independent protocol, pre-outcome audit, implementation, and numerical/decision reviews. Clean joint-error AURC was **0.34841088550398513** for the equal-weight seed ensemble versus individual values **0.33015099065327164**, **0.39142361939412457**, and **0.37180001796641765** (equal mean **0.364458209337938**). The primary ensemble-minus-mean delta was **-0.016047323833952853**, with a 10,000-resample paired match-cluster percentile 95% interval of **[-0.02435121521396623, -0.007468822881307864]**, so the frozen ranking hypothesis is supported. A second complete run `boundaryvar-ensemble-review-20261212T220904838843Z` byte-matched every deterministic scientific artifact. The ensemble retained clean binary balanced accuracy **0.5**, zero No Offence recall, zero Red recall, severity-2 candidate NLL **0.083340581903209**, and severity-2 out-of-set error **0** over 62 actions. Severity-4 support was only 8 actions and its out-of-set error was **0.5**. Overall supervised candidate NLL's **-0.01314348675816035** gap is descriptive Jensen concavity, not independent evidence. These fixed-checkpoint validation results establish neither reviewer benefit nor deployment safety; no promotion, calibration, or test unlock occurred. See `artifacts/ensemble-review/boundaryvar-ensemble-review-20261212T220712840488Z/report.md` and its complete CSV/JSON exports.

Do not compare automatically discovered latest runs or present smoke/limited caches as scientific evidence. Test features and test predictions remain locked until the protocol and final methods are frozen.

Register an experiment before a scientific run with its hypothesis, changed factor, cohort, seed plan, and validation-only selection rule. Do not add smoke outputs to the scientific registry or compare automatically discovered latest runs.

## EventMiner metadata pilot

EventMiner records StatsBomb's observed referee decisions; it does not infer independent foul truth, No Offence, Between, VAR history, or MVFouls-equivalent severity coverage. Its cache and outputs are local-only rights-gated artifacts, and video extraction remains blocked until authorized matching footage is registered.

The completed pilot gathered matches `3930158`, `3857271`, and `3869685`, producing **102 root incidents: 95 supervised and 7 unresolved**. The supervised outcomes contain 83 No Card, 11 Yellow, and 1 Red; seven additional No Card roots are conservatively unresolved because advantage callbacks cannot be verified. All 14 UUID-keyed source assertions and all schema/cross-record validators passed. Two independent output directories produced byte-identical data and audit files. No No Offence labels were inferred, and no video was extracted.

The three-match pilot requires the independently derived `configs/eventminer_pilot_assertions.json`. That UUID-keyed source-fact fixture is kept local and is not redistributed while its status under the StatsBomb terms is unresolved; the pilot must not run without it. Once present locally, run from the repository root:

```bash
uv run python experiments/mine_incidents.py \
  --config configs/experiments/eventminer-statsbomb.yaml \
  --output-dir artifacts/eventminer/statsbomb-pilot
```

The command refuses nonempty outputs and builds `incidents.jsonl`, `exclusions.csv`, `summary.json`, `audit.json`, and `provenance.json` through staging. For reproducibility comparisons, the first four files must be byte-identical across new output directories. Canonicalize provenance by removing only its declared `created_at` and `output_path` fields before canonical JSON comparison; input hashes, source revisions, configuration identity, and scientific fields must remain identical.

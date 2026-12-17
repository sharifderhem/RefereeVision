# Research evidence and current status

**Status date: 2026-12-17.** This is the canonical source for usable-data totals, historical reference metrics, study outcomes, and current research status. Experiment commands and configurations are registered in `experiments/README.md`; methodology and future work belong to `docs/research-roadmap.md`; literature and claim boundaries belong to `docs/research/boundaryvar-review/positioning.md`.

## Terminology: facts, decisions, and interpretations

- **Observed fact:** a measured value tied to its split, cohort, supports, and provenance. Validation measurements are development evidence; sealed-test measurements come from the single frozen evaluation.
- **Frozen decision:** the output of a preregistered directional rule. **ACCEPT** applies only to the named contrast and gates. **REJECT** applies only to the registered improvement hypothesis, not to every possible effect or method. **INCONCLUSIVE** is unresolved, not a negative finding.
- **Interpretation or judgment:** a conclusion about class adequacy, calibration, causation, or deployment. It is stated separately from the frozen statistical decision.
- **Descriptive or hypothesis-generating evidence:** secondary analyses such as attention weights, view subsets, final-epoch sensitivity, and EventMiner exports. They require a new frozen protocol before becoming confirmatory hypotheses.
- **Compute status:** `INCONCLUSIVE_COMPUTE` means that no adaptation performance decision exists.

For the sealed evaluation, **H1 ACCEPT** concerns only severity-2 candidate NLL, and **H2 ACCEPT** concerns only ensemble AURC relative to the individual mean. Neither accepts a safe, calibrated, promotable, or reviewer-beneficial model. EventMiner labels are StatsBomb-observed referee decisions, not independent foul truth or model-performance evidence.

## Current boundary

- The current model classifies supplied action clips. It does not detect events in full matches, and no real-time claim has been benchmarked.
- Development findings below are validation-only unless explicitly labelled as sealed-test evidence. Exactly one sealed test evaluation has completed under the frozen protocol; both frozen co-primary rules returned **ACCEPT** independently. No further test tuning, rerun, or test-driven development is permitted.
- No model or checkpoint is promoted, no calibrated deployment artifact exists, and no reviewer-benefit or deployment-safety claim is established.
- The package contains experimental BoundaryVAR inference and promoted-artifact foundations, but no application service or UI exists. Production requirements remain governed by `docs/production-roadmap.md`.
- Smoke checks and EventMiner metadata exports are pipeline validation, not model-performance evidence.

## Usable MVFouls data

These are the current usable action totals under the declared clean/grey label policy. `clean` contains No Offence, offence with severity 1, and offence with severity 3 or 5; severity 2, severity 4, and `Between` are reported separately. All views of an action remain together.

| Split | Actions | Matches | Clips | Clean | Severity 2 | Severity 4 | Between |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 2,881 | 282 | 6,534 | 2,340 | 401 | 44 | 96 |
| Validation | 410 | 45 | 968 | 325 | 62 | 8 | 15 |
| Sealed test | 297 | 28 | 695 | 248 | 30 | 4 | 15 |
| **Total** | **3,588** | **355** | **8,197** | **2,913** | **493** | **56** | **126** |

The historical three-class clean-cohort anchor remains 2,340 train / 325 validation / 248 test actions. Constructing test manifests was not evaluation; the single subsequent sealed evaluation is documented below. The sealed split remains excluded from all further development.

## Historical preserved baseline

The preserved run `original_studio_run_20260330_193632` used 2,340 training actions and 325 validation actions. Its final validation results were:

| Metric | Value |
|---|---:|
| Accuracy | 0.59692 |
| Balanced accuracy | 0.39447 |
| Macro F1 | 0.37007 |
| No Offence recall | 0.0000 |
| Offence - No Card recall | 0.8750 |
| Offence - Card recall | 0.3084 |

The model missed every No Offence action despite its accuracy. These are historical reference values from the preserved original run, not newly reproduced results from the rewritten code. The original records remain under `original_studio/checkpoints/`.

## Sealed locked-test evaluation

**Evaluation:** `boundaryvar-final-20261216`
**Status:** exactly one sealed test completed and independently audited; **H1 ACCEPT** and **H2 ACCEPT** independently; absolute clean-safety inadequacy persists; no further test-driven development.

**Definitive artifacts:**

- Evaluation: `artifacts/locked-test/evaluations/boundaryvar-final-20261216`
- Analysis report: `artifacts/locked-test/evaluations/boundaryvar-final-20261216/analysis/report.md`
- Pre-test audit: `artifacts/locked-test/boundaryvar-locked-test-audit-20261216T213410646088Z`

### Protocol and audit

The frozen evaluation used **one feature invocation** and **one model invocation per six checkpoints**. Deterministic recompute passed. Hash-only verification covered **43 files**; the root manifest SHA-256 was `174476181e155060c575b9185906bfeab32ddb3c27bc188e5845c0f01108433d`. Independent reviewer `agent-62` returned **GO**.

The cache shape was **297 × 4 × 768**, covering **695 views**. Cohorts were:

| Cohort | Actions | Matches |
|---|---:|---:|
| Clean | 248 | 28 |
| Severity 2 | 30 | 16 |
| Severity 4 | 4 | 4 |
| Between | 15 | 12 |

Overall supervised evaluation covered **282 actions**. Both co-primary analyses used RNG seed `20261220`, were evaluated in the frozen order **H1 then H2**, and used **10,000 finite paired match-cluster bootstrap replicates** with **97.5% Bonferroni percentile intervals**. Their decisions are independent; there is no composite winner.

### H1: candidate ensemble severity-2 NLL

H1 compared the candidate ensemble with the soft ensemble on **30 severity-2 actions from 16 matches**. Lower NLL is better.

- Candidate ensemble NLL: **0.06436207035053663**.
- Soft ensemble NLL: **0.07418671439486887**.
- Candidate-minus-soft delta: **-0.00982464404433224**.
- 97.5% Bonferroni interval: **[-0.016587395362002755, -0.0035563907834354506]**.
- Decision: **ACCEPT**.

### H2: candidate ensemble clean selective ranking

H2 compared maximum-confidence clean joint-error AURC for the candidate ensemble with the equal mean of its three individual runs on **248 clean actions from 28 matches**. Lower AURC is better.

- Individual candidate AURCs: **0.28855485661980307**, **0.37728977122505725**, and **0.3694296976022693**.
- Equal individual mean: **0.34509144181570983**.
- Candidate ensemble AURC: **0.3243821978298071**.
- Ensemble-minus-individual-mean delta: **-0.020709243985902737**.
- 97.5% Bonferroni interval: **[-0.03509884190150782, -0.006601003622662588]**.
- Decision: **ACCEPT**.

### Clean candidate/soft safety outcomes

The table reports candidate versus soft clean outcomes. These are descriptive safety outcomes, not additional hypothesis decisions.

| Metric | Candidate | Soft |
|---|---:|---:|
| Joint accuracy | 0.5766129032258065 | 0.5766129032258065 |
| Joint balanced accuracy | 0.3174019607843137 | 0.30718954248366015 |
| Joint macro F1 | 0.291301775147929 | 0.28578819233110164 |
| Joint No Offence recall | 0 | 0 |
| Joint No Card recall | 0.6666666666666666 | 0.6993464052287581 |
| Joint Yellow recall | 0.6029411764705882 | 0.5294117647058824 |
| Joint Red recall | 0 | 0 |
| Binary accuracy | 0.9112903225806451 | 0.9112903225806451 |
| Binary balanced accuracy | 0.5 | 0.5 |
| Binary No Offence recall | 0 | 0 |
| Binary Offence recall | 1 | 1 |

Rows of the following confusion matrices are actual labels and columns are predicted labels, ordered **No Offence, No Card, Yellow, Red**.

Candidate:

```text
[[0, 15,  7, 0],
 [0, 102, 51, 0],
 [0, 27,  41, 0],
 [0, 3,   2, 0]]
```

Soft:

```text
[[0, 15,  7, 0],
 [0, 107, 46, 0],
 [0, 32,  36, 0],
 [0, 3,   2, 0]]
```

No Offence recall was **0/22** and Red recall was **0/5** in both arms. These absolute failures make the models inadequate for clean-safety deployment despite H1/H2 acceptance. No model is promoted, no calibrated deployment artifact exists, and no production-readiness or reviewer-benefit claim follows. No further test tuning, rerun, or test-driven development is permitted.

## Initial BoundaryVAR supervision study

**Experiment:** `boundaryvar`
**Study:** `boundaryvar-study-20261208T212333925832Z`
**Status:** twelve-run validation study completed; narrow boundary-NLL hypothesis supported, clean safety requirement failed, no promotion.

Candidate, 50/50 soft, hard-boundary, and clean-only heads were trained with seeds 42/43/44 under the frozen-feature protocol. Checkpoints were selected by raw validation severity-2 joint candidate NLL; `Between` remained eval-only.

- Mean severity-2 joint candidate NLL was **0.083544** for candidate-set supervision versus **0.091175** for matched soft targets.
- The paired match-cluster 95% interval for candidate minus soft was **[-0.010393, -0.004692]** over **62 actions from 35 matches**.
- Clean No Offence recall was **zero in every candidate and soft run**, so the clean safety hypothesis did not hold.

This supports only the narrow validation finding on severity-2 candidate NLL. At this development stage, it did not establish clean classification safety or authorize test evaluation or promotion.

## Exhaustive view-subset analysis

The exhaustive analysis evaluated **1,938 correlated non-empty view-subset predictions per run** for each of the six candidate/soft runs and reproduced their full-view predictions. Absent views remained masked.

All available views had lower NLL than mean single-view and leave-one-out subsets in every scored cohort and seed. Subset instability and raw confidence motivated descriptive follow-up on clean-cohort selective prediction, while offence Jensen-Shannon disagreement was weak. These are observational, uncalibrated results without match-cluster view-effect intervals; they do not establish view-effect significance, reviewer benefit, or causal camera recommendations.

## Whole-joint application of binary offence weights

**Experiment:** `boundaryvar-binary-weights`
**Study:** `boundaryvar-study-20261209T103734289887Z`
**Status:** twelve fresh runs matched to the initial twelve runs; correction **not promoted**.

This study tested fit-only binary offence class weights applied at the whole-joint-objective level. It used identical cohorts, targets, a 30-epoch budget, seeds 42/43/44, and checkpoint selection against the unweighted study. All **12 pairs** passed compatibility audits.

Across methods, clean binary No Offence recall improved by **0.156863–0.176471**, while severity-2 NLL regressed by **0.199134–0.232424**. Binary balanced-accuracy intervals crossed zero.

For candidate supervision specifically:

- Clean binary No Offence recall changed from **0 to 0.156863**.
- Binary balanced accuracy changed from **0.500000 to 0.524021**, with the 95% match-cluster interval for the delta crossing zero.
- Mean severity-2 NLL regressed from **0.083544 to 0.303815**.
- Out-of-set error increased from **0 to 0.166667**.

Similar boundary regressions occurred for the other methods. The correction is therefore **not promoted**. Reports are under `artifacts/comparisons/`.

## Binary-offence-component-only weighting

**Experiment:** `boundaryvar-offence-component-weights`
**Study:** `boundaryvar-study-20261210T173642525734Z`
**Status:** twelve matched non-smoke runs completed; correction **rejected**.

This follow-up isolated fit-only binary weights to the binary offence loss, leaving conditional sanction losses unweighted. It passed the provenance, cache, split, selection, and prediction-alignment audits.

For candidate supervision:

- Clean binary No Offence recall changed from **0 to 0.176471**.
- Binary balanced accuracy changed from **0.500000 to 0.530962**.
- Joint balanced accuracy changed from **0.298948 to 0.306610**.
- Joint macro F1 changed from **0.278689 to 0.290000**.
- Severity-2 NLL regressed from **0.083544 to 0.310554**; the paired 95% match-cluster interval for the delta was **[0.177687, 0.282106]**.
- Out-of-set error increased from **0 to 0.161290**; the paired 95% match-cluster interval for the delta was **[0.090476, 0.241935]**.

The pre-registered severity gates failed, so the correction is **rejected** and did not proceed to calibration. All **24 bootstrap intervals** used **5,000 valid resamples**. The full report is `artifacts/comparisons/boundaryvar-offence-component-weights.md`.

## Post-hoc operating thresholds

**Experiment:** `boundaryvar-operating-thresholds`
**Study:** `boundaryvar-operating-thresholds-20261210T190949246396Z`
**Status:** six-checkpoint post-hoc validation study completed; binary thresholding and gated joint decisions **rejected**.

Six clean-calibration thresholds were frozen before validation outcomes were accessed. Every saved probability and candidate NLL was exactly reproduced in the original Lightning environment.

For candidate supervision:

- Clean binary No Offence recall changed from **0 to 0.480392**.
- Binary balanced accuracy changed from **0.500000 to 0.608466**.
- The paired 95% match-cluster interval for the balanced-accuracy improvement was **[0.052390, 0.160438]**.
- Clean joint balanced accuracy and macro F1 also increased.
- Severity-2 binary offence and gated-joint out-of-set errors both increased from **0 to 0.268817**, with a 95% delta interval of **[0.179478, 0.358984]**.

The two out-of-set errors are identical by construction under the coherent gate, not independent findings. The frozen severity guardrail failed, so neither decision rule is promoted. Candidate NLL remained unchanged by construction: this was a decision-rule trade-off, not improved probability quality. Selective-review curves are descriptive exports and do not establish reviewer benefit.

The full report is `artifacts/thresholds/boundaryvar-operating-thresholds-20261210T190949246396Z/report.md`.

## Fresh pooling comparison

**Experiment:** `boundaryvar-pooling`
**Study:** `boundaryvar-study-20261211T182810083325Z`
**Revision:** `5ccb2391b66c312e70b112e4d787e2e3f0d1a822`
**Status:** twelve fresh factorial validation runs completed; mean pooling **rejected**.

Fresh max/mean arms were trained for candidate/soft supervision with seeds 42/43/44. Every method/seed pooling pair had identical initial-parameter hashes and batch-order fingerprints, and every selected/final checkpoint reproduced its saved probabilities.

For candidate supervision, mean versus max pooling produced:

- Clean binary and joint No Offence recall of **0** in both arms.
- Binary balanced accuracy of **0.5** in both arms.
- Clean joint balanced accuracy changing from **0.298948 to 0.285082**.
- Macro F1 changing from **0.278689 to 0.265379**.
- Severity-2 NLL changing from **0.083544 to 0.082377**.
- A severity-2 NLL delta interval of **[-0.009304, 0.006681]**, which failed the frozen non-regression requirement.
- Zero severity-2 decision errors in both arms.

**Nine of 16 candidate gate checks failed**, so mean pooling is **rejected**. All **45 selected-checkpoint** and **45 final-epoch** bootstrap contrasts used **10,000 valid resamples**.

Final-epoch sensitivity was hypothesis-generating only: candidate mean joint No Offence recall reached **0.078431**, while severity-2 NLL worsened from **0.082377** at selected checkpoints to **0.160806** at final checkpoints. It cannot reverse the selected-checkpoint decision. Fresh max selected metrics reproduced the December 8 max records to stored precision as secondary computational context, not independent scientific evidence.

The full report is `artifacts/lightning/pooling/comparison/report.md`.

## Checkpoint-selector feasibility

**Experiment:** `boundaryvar-selector-feasibility`
**Study:** `boundaryvar-selector-feasibility-20261211T204144544392Z`
**Status:** history replay completed; decision **STOP**; selector family closed.

The replay audited all three explicit candidate/max histories and all **90 epoch records total (30 per seed)**. The frozen conjunction used a **0.01** per-seed severity-2 NLL feasibility allowance. Seeds 42/43/44 each had **zero eligible epochs**.

A pre-replay schema amendment removed only the mathematically redundant severity-2 binary-error input and marked **eight unavailable history fields** as `NA` and unmeasured; original/amended hashes were recorded and no substantive gate changed. The selector family is closed without retraining, fallback, alternative epochs, margin tuning, cross-fitted confirmation, uncertainty, or promotion claims.

The complete report is `artifacts/selector-feasibility/boundaryvar-selector-feasibility-20261211T204144544392Z/report.md`.

## Full-backbone adaptation

**Experiment:** `boundaryvar-adapt`
**Smoke:** `boundaryvar-adapt-20261212T100158102579Z`
**Scientific study:** `boundaryvar-adapt-study-20261212T110022633498Z`
**Status:** **`INCONCLUSIVE_COMPUTE`** after three of six runs; no adaptation performance contrast or model decision is available.

The protocol compares full VideoMAE adaptation with a fresh frozen control under candidate supervision, seeds 42/43/44, identical **1,144 updates**, head initialization/order/dropout, and raw severity-2 selection. The compute gate used a two-hour smoke limit and a **48-T4-hour** study cap.

The full-cohort T4 smoke passed all parity, masking, gradient, checkpoint/reload, pairing, and compute checks under revision `3046a1d`:

- Smoke consumption: **0.897358 T4-hours**.
- Peak adapted GPU memory: **1.81 GiB**.
- Projection for six runs including 15% contingency: **20.594004 total T4-hours**.

The scientific study completed frozen/42, adapted/42, and frozen/43. Lightning stopped during adapted/43 and refused the T4 restart for insufficient balance, leaving adapted/43 and both seed-44 runs incomplete. The conservative recorded allocation proxy was **9.739947 hours**, below the 48-hour cap.

Paired/bootstrap CSVs are empty and all **16 gates are incomplete**. The outcome is neither acceptance nor rejection of adaptation. The final manifest and report hashes were verified after download. The contrast-free partial report is `artifacts/lightning/adaptation/comparison/report.md`.

## Fixed-checkpoint seed-ensemble review

**Experiment:** `boundaryvar-ensemble-review`
**Primary analysis:** `boundaryvar-ensemble-review-20261212T220712840488Z`
**Deterministic repeat:** `boundaryvar-ensemble-review-20261212T220904838843Z`
**Status:** completed and independently verified; fixed-checkpoint ranking hypothesis supported; no promotion.

The CPU-only analysis combined the three completed fresh candidate/max selected checkpoints from the pooling study, seeds 42/43/44, with equal probability weights. The single changed factor was probability aggregation across training seeds; no retraining, threshold tuning, test access, or incomplete adaptation output was used.

Independent reviewers approved the protocol, pre-outcome alignment/reproduction audit, implementation, and final numerical/decision audit. Recorded pre-outcome amendments corrected only the cache action-ID schema (**0 through 410 excluding 221**) and audit-only cross-runtime replay tolerances. Saved hash-pinned float64 predictions remained the sole scientific probability source.

The primary endpoint was clean joint-error area under the risk-coverage curve over **325 clean validation actions**, using complete confidence-tie groups and a `(coverage=0, risk=0)` origin. Uncertainty used **10,000 paired validation match-cluster percentile resamples**, seed `20261215`.

### Primary ranking result

- Ensemble clean joint-error AURC: **0.34841088550398513**.
- Individual AURCs: **0.33015099065327164**, **0.39142361939412457**, and **0.37180001796641765**.
- Equal individual mean: **0.364458209337938**.
- Ensemble-minus-mean delta: **-0.016047323833952853**.
- Paired match-cluster 95% interval: **[-0.02435121521396623, -0.007468822881307864]**.

The frozen ranking hypothesis is supported. The second complete run byte-matched every deterministic scientific artifact.

### Safety and descriptive outcomes

- Clean binary balanced accuracy remained **0.5**.
- Binary and joint No Offence recall and Red recall remained **0**.
- Severity-2 candidate NLL was **0.083340581903209**, with out-of-set error **0** over **62 actions**.
- Severity-4 out-of-set error was **0.5** over only **8 actions**.
- Overall supervised candidate NLL over **395 clean + severity-2 + severity-4 actions** was **0.8186015962395482** for the ensemble versus an individual mean of **0.8317450829977086**.
- The overall-NLL ensemble-minus-mean gap was **-0.01314348675816035**. This nonpositive gap is descriptive Jensen concavity, not an independent improvement test.

These results are conditional on the three fixed checkpoints and describe validation match sampling only. At this development stage, they did not establish reviewer benefit, workload savings, broad classification safety, calibration, promotion, test authorization, or deployment readiness. The primary report is `artifacts/ensemble-review/boundaryvar-ensemble-review-20261212T220712840488Z/report.md`.

## BoundaryVAR selective-ranking review

**Experiment:** `boundaryvar-selective-ranking-review`
**Status:** completed and independently checked; offence Jensen-Shannon ranking hypothesis **REJECT**; subset-instability ranking hypothesis **INCONCLUSIVE**; no promotion.

**Artifacts:**

- Primary: `artifacts/selective-ranking-review/boundaryvar-selective-ranking-review-20261214T202106265059Z`
- Deterministic repeat: `artifacts/selective-ranking-review/boundaryvar-selective-ranking-review-20261214T202151615946Z`
- Pre-outcome audit: `artifacts/selective-ranking-review/boundaryvar-selective-ranking-review-audit-20261214T201223540997Z`

This validation-only CPU reanalysis used the frozen three-seed ensemble and cached candidate view/subset predictions. Two co-primary hypotheses compared offence Jensen-Shannon disagreement and subset instability against maximum-confidence ranking on **325 clean validation actions from 45 matches**. Every ranking used the common saved ensemble errors. AURC retained complete confidence-tie groups, used a `(coverage=0, risk=0)` origin, and integrated risk against empirical coverage with the trapezoidal rule.

The paired match-cluster bootstrap used seed `20261216` and produced **10,000 finite replicates**. Each co-primary contrast used a **97.5% Bonferroni percentile interval**. Deltas are signal minus the maximum-confidence baseline; lower AURC is better.

| Ranking signal | AURC | Delta versus baseline | 97.5% Bonferroni interval | Hypothesis decision |
|---|---:|---:|---|---|
| Maximum-confidence baseline | 0.34841088550398513 | — | — | Reference |
| Offence Jensen-Shannon disagreement | 0.4723601402881539 | +0.12394925478416874 | [0.030087456702946356, 0.21728936889252726] | **REJECT** |
| Subset instability | 0.33497696175754543 | -0.013433923746439702 | [-0.052017476200746655, 0.024549253677123177] | **INCONCLUSIVE** |

Offence Jensen-Shannon disagreement significantly worsened ranking under the co-primary improvement hypothesis. The subset-instability interval includes both improvement and regression, so that hypothesis is inconclusive.

Independent pre-outcome and final numerical reviews by `agent-62` returned **GO**. The primary and repeat runs byte-matched all deterministic scientific artifacts except the declared environment timestamp.

Classification and NLL were unchanged. Validation reuse was development evidence, not independent confirmation. At this development stage, the results established no reviewer benefit, calibration, test authorization, promotion, deployment readiness, or workload-saving claim.

## BoundaryVAR direct-joint study

**Experiment:** `boundaryvar-direct-joint`
**Status:** completed and independently checked; final decision **REJECT**.

**Definitive artifacts:**

- Study: `artifacts/runs/boundaryvar-direct-joint-study-20261214T222002004015Z`
- Primary report: `artifacts/comparisons/boundaryvar-direct-joint/boundaryvar-direct-joint-report-20261214T222109964028Z`
- Deterministic repeat: `artifacts/comparisons/boundaryvar-direct-joint/boundaryvar-direct-joint-report-20261214T222109964028Z-repeat`
- Pre-training audit: `artifacts/direct-joint/boundaryvar-direct-joint-audit-20261214T221536002440Z`

Earlier integrity-failed or superseded training/report attempts are excluded. The final implementation fixed nested-manifest verification, aligned the float32 probability-reader tolerance to the writer's `1e-6` tolerance without renormalization, and fixed scalar safety serialization. Independent pre-training and final numerical reviews by `agent-62` returned final **GO**.

The definitive study used **six fresh paired CPU frozen-feature runs**: three coherent two-head hard controls and three direct four-way softmax models with seeds 42/43/44. Each pair used identical hard mapping, cohort, optimization, **30-epoch / 1,080-update** budgets, and strict severity-2 selection. Projection, global RNG, batch, and dropout fingerprints matched exactly within pairs. No historical controls were used.

### Primary direct-minus-control comparison

The primary endpoint was severity-2 joint candidate NLL over **62 actions from 35 matches**. Lower is better.

| Seed | Coherent two-head control | Direct four-way softmax | Direct-minus-control delta | Selected epochs, control/direct |
|---:|---:|---:|---:|---:|
| 42 | 0.0798376296176079 | 0.08284925904832031 | 0.003011629430712412 | 28/28 |
| 43 | 0.07957654428911931 | 0.0825642405334543 | 0.0029876962443349947 | 30/14 |
| 44 | 0.07415405349367452 | 0.09499223818898242 | 0.020838184695307904 | 20/20 |

Direct four-way parameterization worsened severity-2 NLL in every seed. Mean direct-minus-control delta was **+0.008945836790118436**. The paired match-cluster **95% interval was [0.0033203777702541996, 0.014491552145376006]**, using bootstrap seed `20261217` and **10,000 finite replicates**. Replay error was **0 for all six runs**.

### Safety outcomes

| Mean safety metric | Direct | Control | Direct-minus-control delta | Gate |
|---|---:|---:|---:|---|
| Binary balanced accuracy | 0.5 | 0.5 | 0 | PASS |
| Binary Offence recall | 1 | 1 | 0 | PASS |
| Joint balanced accuracy | 0.2754319955406912 | 0.28473383500557414 | -0.009301839464882944 | **FAIL** |
| Joint macro F1 | 0.24846534829341393 | 0.2648605639723565 | -0.016395215678942587 | **FAIL** |

All **12 per-seed No Offence, Red, and severity-2 out-of-set non-regression gates** passed with delta **0**. These passes do not establish adequate absolute performance: both arms retained **zero No Offence and Red recall**.

The final decision is **REJECT** for two independent reasons: the primary delta is positive with an interval lower bound above zero, and the joint balanced-accuracy and macro-F1 safety gates fail. Secondary and final-epoch analyses provide no rescue.

The deterministic repeat byte-matched the CSV, Markdown, replay, and canonical report JSON artifacts. The final **16-gate schema** was valid. Validation reuse was development evidence, not independent confirmation. This study did not authorize test evaluation, calibration, promotion, deployment readiness, or reviewer-benefit claims.

## BoundaryVAR view-attention study

**Experiment:** `boundaryvar-view-attention`
**Status:** completed and independently checked; final decision **REJECT**.

**Definitive artifacts:**

- Study: `artifacts/runs/boundaryvar-view-attention-study-20261216T151511632366Z`
- Primary report: `artifacts/comparisons/boundaryvar-view-attention/boundaryvar-view-attention-report-20261216T152011492706Z`
- Deterministic repeat: `artifacts/comparisons/boundaryvar-view-attention/boundaryvar-view-attention-report-20261216T152011492706Z-repeat`
- Pre-training audit: `artifacts/view-attention/boundaryvar-view-attention-audit-20261216T150402375484Z`

Independent reviewer `agent-62` returned final **GO**. All six replay errors were **0**, and the deterministic repeat passed.

The study used **six fresh paired CPU runs** comparing candidate/max with candidate/attention models using seeds 42/43/44. The minimal scalar content scorer was `a^T z`, with **128 zero-initialized parameters**. Initialization therefore produced a uniform valid-view mean; there was no third mean-pooling arm. The base model had **99,077 parameters** and the attention model **99,205**, an increase of **128 parameters (0.129%)**. This extra capacity is a declared capacity confound.

Both arms used identical candidate supervision, projection, two heads, cohort, optimizer, **30-epoch / 1,080-update** budgets, and severity-2 selection. Projection, head, RNG, batch, and dropout fingerprints matched exactly within pairs. The scorer changed after the first update. This minimal comparator is neither an extended-VARS reproduction nor an architectural-novelty claim.

### Primary attention-minus-max comparison

The primary endpoint was severity-2 joint candidate NLL over **62 actions from 35 matches**. Lower is better.

| Seed | Candidate/max | Candidate/attention | Attention-minus-max delta | Selected epochs, max/attention |
|---:|---:|---:|---:|---:|
| 42 | 0.08152601267440376 | 0.09400421535811412 | 0.01247820268371036 | 17/28 |
| 43 | 0.08247436589826765 | 0.08214691354815981 | -0.00032745235010783746 | 30/14 |
| 44 | 0.07483298994247102 | 0.08606786107199953 | 0.011234871129528506 | 20/20 |

Attention worsened severity-2 NLL in **two of three seeds** and overall. Mean attention-minus-max delta was **+0.00779520715437701**. The paired match-cluster **95% interval was [0.0008104503279133032, 0.014435488343249087]**, using bootstrap seed `20261218` and **10,000 finite replicates**.

### Safety outcomes

| Mean safety metric | Attention | Max | Attention-minus-max delta | Gate |
|---|---:|---:|---:|---|
| Binary balanced accuracy | 0.5 | 0.5 | 0 | PASS |
| Binary Offence recall | 1 | 1 | 0 | PASS |
| Joint balanced accuracy | 0.29138795986622074 | 0.298494983277592 | -0.0071070234113712605 | **FAIL** |
| Joint macro F1 | 0.27251026451325 | 0.27894669657807947 | -0.006436432064829467 | **FAIL** |

All **12 per-seed non-regression gates** passed with delta **0**. These passes do not establish adequate absolute performance: attention retained **zero No Offence and Red recall in every seed**.

The final decision is **REJECT** independently on the primary endpoint and on the failed joint balanced-accuracy and macro-F1 safety gates. All **16 gate schemas** were valid. Final-epoch analysis provided no rescue.

### Descriptive attention exports

Each seed exported all **410 validation actions** and **1,640 descriptive rows**. View-count composition was:

| Available views | Actions | Matches |
|---:|---:|---:|
| 2 | 291 | 44 |
| 3 | 90 | 36 |
| 4 | 29 | 20 |

There were no singleton-view actions. Attention weights are descriptive only: they are not causal importance measurements and do not support camera recommendations.

Validation reuse was development evidence, not independent confirmation. This study did not authorize test evaluation, calibration, promotion, deployment readiness, or reviewer-benefit claims.

## BoundaryVAR direct-joint class weighting

**Experiment:** `boundaryvar-direct-joint-weights`
**Status:** completed and independently checked; final decision **REJECT**.

**Definitive artifacts:**

- Study: `artifacts/runs/boundaryvar-direct-joint-weights-study-20261216T204420057158Z`
- Primary report: `artifacts/comparisons/boundaryvar-direct-joint-weights/boundaryvar-direct-joint-weights-report-20261216T204536422942Z`
- Deterministic repeat: `artifacts/comparisons/boundaryvar-direct-joint-weights/boundaryvar-direct-joint-weights-report-20261216T204536422942Z-repeat`
- Pre-training audit: `artifacts/direct-joint-weights/boundaryvar-direct-joint-weights-audit-20261216T203542545771Z`

Independent reviewer `agent-62` returned final **GO**. All replay errors were **0**, and the deterministic repeat passed.

The study used **six fresh direct-model runs** forming three unweighted/weighted pairs with seeds 42/43/44. Fit-only class counts were **[258, 1359, 581, 16]**, producing `N/(4n)` weights **[369/172, 123/302, 1107/1162, 34.59375]**. The weighted objective was `sum(wCE)/sumw`. Entire initialization, RNG, batches, dropout, and **1,080-update** budgets matched within pairs, and checkpoint selection remained unweighted.

### Primary weighted-minus-control comparison

The primary endpoint was severity-2 joint candidate NLL. Lower is better.

| Seed | Direct unweighted control | Direct weighted | Weighted-minus-control delta | Selected epochs, control/weighted |
|---:|---:|---:|---:|---:|
| 42 | 0.07419679091435621 | 0.267117856458172 | 0.19292106554381577 | 28/28 |
| 43 | 0.07909361467561409 | 0.2695030297357696 | 0.19040941506015552 | 14/30 |
| 44 | 0.09279552769391798 | 0.28154557487666093 | 0.18875004718274296 | 25/20 |

Mean weighted-minus-control delta was **+0.19069350926223808**. The paired match-cluster **95% interval was [0.15550678158654022, 0.2342300731408943]**, using bootstrap seed `20261219` and **10,000 finite replicates**.

### Safety outcomes

Severity-2 out-of-set error regressed in every seed:

| Seed | Weighted | Control | Gate |
|---:|---:|---:|---|
| 42 | 0.12903225806451613 | 0 | **FAIL** |
| 43 | 0.14516129032258066 | 0 | **FAIL** |
| 44 | 0.11290322580645161 | 0 | **FAIL** |

| Mean safety metric | Weighted | Control | Weighted-minus-control delta | Gate |
|---|---:|---:|---:|---|
| Binary balanced accuracy | 0.4865743548278418 | 0.5 | -0.013425645172158218 | **FAIL** |
| Binary Offence recall | 0.9633447880870561 | 1 | -0.03665521191294385 | **FAIL** |
| Joint balanced accuracy | 0.3227219817692964 | 0.27278428093645485 | +0.04993770083284155 | PASS |
| Joint macro F1 | 0.3167113100955622 | 0.23598098688672342 | +0.08073032320883877 | PASS |

Weighted joint No Offence recall was **0.20588235294117646 in every seed**. Weighted binary No Offence recall was **0.029411764705882353** for seed 42 and **0** for seeds 43/44. Red recall remained **0** throughout.

There were **five failed safety gates** in total: three per-seed severity-2 out-of-set regressions, binary balanced accuracy, and binary Offence recall. Combined with the primary NLL regression, these failures require **REJECT** despite the joint balanced-accuracy and macro-F1 improvements.

This completes the essential frozen-feature model comparison table. The separately frozen final protocol led to the single sealed evaluation reported above; no promotion or further sweeps follow.

## EventMiner metadata pilot

**Experiment:** `eventminer-statsbomb-pilot`
**Status:** metadata pipeline validation completed; authorized matching video is not registered, so synchronization and extraction remain blocked.

The pilot used StatsBomb matches `3930158`, `3857271`, and `3869685`, pinned to upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`.

- The pipeline produced **102 foul roots: 95 supervised observed decisions and 7 unresolved advantage cases**.
- Supervised outcomes were **83 No Card, 11 Yellow, and 1 Red**.
- The seven additional No Card roots were conservatively unresolved because advantage callbacks could not be verified.
- All **14 independent UUID-keyed source assertions** and all schema/cross-record validators passed.
- Two independent output directories produced byte-identical `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json`; provenance comparison canonicalized only its declared run-specific fields.
- No video was extracted.

These labels are referee decisions **as recorded by StatsBomb**, not official reports, independent foul truth, general No Offence/Between supervision, or MVFouls-equivalent borderline severity. No No Offence label was inferred from missing events. The raw data, source-fact fixture, and derived artifacts remain local under the applicable rights terms. This pilot establishes metadata pipeline behavior only, not model performance.

The label, rights, synchronization, and export contracts are in `docs/spark/2026-12-10-automated-referee-event-mining-design.md`; execution instructions are in `experiments/README.md`.

## EventMiner World Cup 2022 scale-up

**Experiment:** `eventminer-statsbomb-world-cup-2022`
**Status:** completed and independently checked; metadata pipeline validation only.

The scale-up used pinned StatsBomb upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. All **64 of 64 selected matches** were processed.

- The pipeline produced **1,775 foul roots**.
- It exported **1,594 supervised observed decisions: 1,420 No Card, 173 Yellow, and 1 Red**.
- It retained **181 unresolved** records. Exclusion reasons can co-occur: **178 advantage callbacks were unverifiable**, **3 had inconsistent foul-won evidence**, and **1 unsupported raw Second Yellow was left unresolved**.
- All **64 per-match audits** and all **8 automatic audit groups** passed.
- The fixed **14-assertion pilot regression** passed separately.
- Deterministic repeat exports produced byte-identical `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json`.

The canonical output references are:

- `artifacts/eventminer/statsbomb-world-cup-2022-final-r1`
- `artifacts/eventminer/statsbomb-world-cup-2022-final-r2`

These final paths supersede the initial r1/r2 outputs as references after declaring `cache_mode` run-specific for provenance comparison.

This scale-up is metadata-only. Its labels are StatsBomb-observed referee decisions, not independent foul truth; it supplies no No Offence, Between, severity-2, or severity-4 labels. No video was extracted, and the cohort is not model-performance evidence. Raw and derived artifacts remain local under the applicable rights terms.

## EventMiner international tournaments expansion

**Experiment:** `eventminer-statsbomb-international-tournaments`
**Status:** completed and independently audited; metadata pipeline validation only.

The expansion used pinned StatsBomb upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. It selected **397 unique matches across 13 seasons** from FIFA World Cup (`43`), Women's World Cup (`72`), UEFA Euro (`55`), and CopaAmerica (`223`). The cohort contained **333 new matches beyond World Cup 2022**.

- Pre-cached inputs covered **65 matches**: the 64 World Cup matches plus pilot match `3930158`.
- The pipeline downloaded **332 new event files**, totaling **1,003,601,102 bytes**, under the **2,147,483,648-byte (2 GiB) cap**.
- Total selected event JSON occupied **1,206,033,205 bytes**.
- Synthetic cap checks passed at the exact byte boundary and verified one-byte-over refusal with **zero retrieval**.

The inventory is `artifacts/eventminer/statsbomb-international-tournaments-inventory/inventory.json`. Canonical final outputs are:

- `artifacts/eventminer/statsbomb-international-tournaments-final-r1`
- `artifacts/eventminer/statsbomb-international-tournaments-final-r2`

### Cohort and audit outcomes

- The pipeline produced **10,639 foul roots**.
- It exported **9,488 supervised observed decisions: 8,515 No Card, 954 Yellow, and 19 Red**.
- It retained **1,151 unresolved** records.
- Exclusion reasons can co-occur: **1,125 advantage callbacks were unverifiable**, **18 records had inconsistent foul-won evidence**, and **12 had unsupported cards**. These produced **1,155 exclusion rows**.
- All **397 per-match audits** and all **8 automatic audit groups** passed.
- The fixed **14-assertion pilot regression** and **64-match World Cup regression** passed.
- Independent reviewer `agent-65` returned **GO**.
- The r1/r2 `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json` were byte-identical, and normalized provenance matched.

No video was extracted. These are StatsBomb-observed referee decisions, not independent truth; they provide no No Offence, Between, or MVFouls-equivalent labels and are not model-performance evidence. Raw and derived artifacts remain local and rights-gated. The expansion counts must not be combined with the World Cup or all-open inventory counts as video training examples.

## EventMiner all-open pinned inventory

**Experiment:** `eventminer-statsbomb-open-data-inventory`
**Status:** completed and independently checked; inventory only, with no full event download launched.

The inventory used pinned StatsBomb upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` and discovered **24 competitions**, **80 competition-season entries**, and **3,961 unique matches**. All discovered matches were accounted for; no matches were dropped.

| Inventory component | Files | Bytes |
|---|---:|---:|
| Exact selected event JSON | 3,961 | 11,992,414,828 |
| Cached event JSON at inventory creation, before the international expansion | 65 | 202,432,103 |
| Remaining event JSON at that inventory snapshot | 3,896 | 11,789,982,725 |
| Inventory metadata, license, and tree | 83 | 9,539,209 |
| **Projected selected cache** | — | **12,001,954,037** |

The exact selected event JSON size is **11,992,414,828 bytes (11.992 GB / 11.169 GiB)**. The cached/remaining rows are the original pre-expansion inventory snapshot; subsequent international-tournament downloads are recorded above rather than retroactively rewriting that artifact. The local inventory artifact is `artifacts/eventminer/statsbomb-open-data-inventory/inventory.json`.

World Cup competition `43`, season `106`, resolves to exactly the same **64 match IDs** as the completed World Cup scale-up. Independent reviewer `agent-65` initially identified a cache-tree missing-file refetch integrity blocker; the implementation was corrected and received final **GO**. The full World Cup regression and the fixed **14-assertion pilot regression** passed after that implementation.

No additional event bodies were downloaded and no videos were retrieved. This is metadata-only inventory evidence and supports no model-performance claim. Raw and derived artifacts remain local and rights-gated.

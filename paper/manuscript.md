# BoundaryVAR: Partial-Label Supervision and Selective Prediction for Multi-View Football Foul Decisions

**Author:** [Author name]  
**Manuscript status:** Complete research draft with independently audited sealed-test results. Submission metadata and venue formatting remain author tasks.

## Abstract

Football foul annotations include consequential borderline decisions that are commonly removed to construct clean classification cohorts. We present BoundaryVAR, a controlled label-policy and safety evaluation for supplied multi-view action clips from SoccerNet MVFouls. BoundaryVAR represents severity-2 and severity-4 annotations as adjacent-sanction candidate sets and optimizes the established partial-label marginal likelihood within a coherent offence and conditional-sanction model. The contribution is the integrated evaluation design and its empirical findings, rather than a new loss, attention mechanism, or autonomous referee.

Across 66 completed controlled training runs, we compare candidate-set supervision with uniform soft targets, hard boundary mappings, clean-only training, pooling and parameterization alternatives, class weighting, operating thresholds, and minimal learned view aggregation. On validation, candidate supervision reduced mean severity-2 joint candidate negative log-likelihood (NLL) from 0.091175 under matched soft targets to 0.083544; the paired match-cluster 95% interval for the candidate-minus-soft difference was [-0.010393, -0.004692]. This narrow probability-quality result did not satisfy the clean-safety requirement: No Offence recall was zero in every initial candidate and soft run. Subsequent corrections either failed to repair this failure or degraded boundary supervision. A fixed three-seed candidate ensemble improved clean joint-error area under the risk-coverage curve relative to its individual-mean reference (delta -0.0160473; 95% match-cluster interval [-0.0243512, -0.00746882]), while offence Jensen-Shannon disagreement worsened selective ranking and subset instability remained inconclusive. EventMiner contributes a secondary, rights-governed metadata-acquisition pipeline, not independent foul truth or model-performance evidence.

The frozen two-co-primary protocol was evaluated once under the sealed test procedure. The frozen H1 rule returned ACCEPT: candidate-ensemble severity-2 NLL was 0.06436207035053663 versus 0.07418671439486887 for the soft ensemble, a delta of -0.00982464404433224 with a 97.5% Bonferroni interval of [-0.016587395362002755, -0.0035563907834354506]. The frozen H2 rule also returned ACCEPT: candidate-ensemble clean AURC was 0.3243821978298071 versus an individual mean of 0.34509144181570983, a delta of -0.020709243985902737 with a 97.5% interval of [-0.03509884190150782, -0.006601003622662588]. These narrow successes did not establish adequate classification: both ensembles had No Offence recall 0/22, Red recall 0/5, and binary balanced accuracy 0.5. The absolute class failures prevent promotion or deployment and preclude general referee-accuracy, calibration, reviewer-benefit, full-match detection, or state-of-the-art claims.

**Keywords:** partial-label learning; candidate sets; multi-view video classification; football refereeing; selective prediction; match-cluster evaluation; data governance

**Terminology:** Observed values are reported with their split, cohort, and supports. ACCEPT or REJECT refers only to a frozen directional decision rule for a named contrast, not general model acceptance or rejection; INCONCLUSIVE means unresolved. Validation results are development evidence, while the sealed test is the single confirmatory evaluation. Interpretations about class adequacy, deployment, causation, and future work are separate from those statistical decisions. The canonical [terminology contract](../docs/research/evidence.md#terminology-facts-decisions-and-interpretations) applies throughout.

## 1. Introduction

Video assistant referee research often formulates foul recognition as hard-label classification over pre-segmented actions. The SoccerNet MVFouls benchmark and the original Video Assistant Referee System (VARS) established a multi-view formulation with offence and sanction targets [@held2023vars]. Subsequent systems have explored attention, temporal modeling, multimodal explanations, retrieval, and domain-pretrained representations [@held2025towardsvars; @held2024xvars; @rao2025matchvision; @pu2026stqnet; @arthur2026foulret]. These advances leave a distinct measurement problem: how should a study supervise and evaluate annotations that deliberately express uncertainty between adjacent decisions?

MVFouls includes severity 2 and severity 4, which lie between No Card and Yellow and between Yellow and Red, respectively, as well as `Between` annotations concerning the offence decision. Treating these records as precise one-hot labels imposes a label policy that the annotation does not state. Discarding them simplifies training but removes exactly the cases for which uncertainty and safety analysis are most relevant. BoundaryVAR therefore treats cohort construction and target semantics as experimental factors. It uses candidate sets for adjacent sanctions, evaluates whether an established candidate-mass objective improves boundary probability quality, and requires clean-class safety results alongside that primary endpoint.

The safety requirement is substantive rather than decorative. A model can obtain useful accuracy or offence recall while classifying every action as an offence. The preserved historical baseline illustrates this failure: its validation accuracy was 0.59692, but its No Offence recall was 0.0000. In the initial BoundaryVAR study, candidate and soft supervision both retained zero No Offence recall in every seed. Later weighting, thresholding, pooling, direct-softmax, attention, and selective-prediction studies are reported with their failures and decision rules rather than summarized as a sequence of improvements.

This paper addresses two research questions:

1. **Label policy:** On identical training actions and matched optimization budgets, does candidate-set supervision improve severity-2 joint candidate NLL over uniform soft targets without degrading clean-class safety?
2. **Selective prediction:** Does a fixed candidate-model seed ensemble improve clean-error ranking over the mean of its individual models, and do view-disagreement signals improve that ranking further?

The corresponding validation answers are deliberately narrow. Candidate supervision improved the severity-2 NLL endpoint but failed clean safety. Fixed-seed ensembling improved its registered AURC contrast, but absolute No Offence and Red recall remained zero; offence Jensen-Shannon ranking was rejected and subset instability was inconclusive. The separately frozen test protocol evaluated only the candidate/soft NLL contrast and the candidate-ensemble AURC contrast as co-primary hypotheses. Both frozen rules returned ACCEPT in one sealed test evaluation, while both ensembles retained zero No Offence and Red recall. These narrow decisions therefore sharpen, rather than remove, the absolute safety limitation.

### 1.1 Contributions

- **A controlled label-policy and safety study.** We apply established marginal-likelihood partial-label supervision to annotation-derived adjacent-sanction sets in a coherent two-head model and compare it with matched soft, hard-boundary, and clean-only policies. The candidate-set objective and probability factorization are established methods; the contribution is their integrated, safety-gated evaluation on MVFouls.
- **A complete account of controlled interventions.** The evidence chronology contains 66 completed controlled training runs across seven studies, with three seeds for final comparisons, matched cohorts and budgets, and explicit negative results for weighting, operating thresholds, mean pooling, direct four-way prediction, minimal attention, and direct-model class weighting.
- **Multi-view and selective-prediction analyses.** Exhaustive masked view-subset predictions characterize within-action sensitivity, while fixed-checkpoint ensemble and ranking reviews evaluate AURC with match-cluster uncertainty. These analyses establish neither causal camera effects nor reviewer workload savings.
- **A secondary acquisition and governance system.** EventMiner extracts provider-recorded foul decisions with deterministic exclusions, source assertions, repeatability checks, provenance, and rights gates. Its labels are observed referee decisions, not independent foul truth or MVFouls-equivalent borderline supervision.
- **A sealed, independently audited test evaluation.** Two co-primary endpoints, checkpoint registries, test supports, tie handling, bootstrap draws, decision rules, and one-shot execution constraints were fixed before test outcomes. Both frozen rules returned ACCEPT with 10,000 finite match-cluster replicates each, while absolute No Offence and Red failures remained decisive against promotion.

## 2. Related Work

### 2.1 Multi-view foul recognition

The original VARS work introduced MVFouls and a multi-view classifier using independent view encoders and max or mean pooling [@held2023vars]. Its principal task excluded `Between`, severity 2, and severity 4 from the clean offence-severity classification setting. Extended VARS studied learned view aggregation and documented subjectivity among football participants [@held2025towardsvars]. Official SoccerNet challenge reports provide stronger external classification references under their own training and evaluation protocols [@cioppa2024soccernetchallenges; @giancola2025soccernetchallenges]. STQNet uses spatial-temporal queries and cross-view attention [@pu2026stqnet], MatchVision provides domain-pretrained soccer representations [@rao2025matchvision], and X-VARS addresses multimodal explanation [@held2024xvars]. These systems establish architectural and benchmark context; their reported scores are not directly comparable with BoundaryVAR's frozen-feature, supplied-split, test-once label-policy contrasts.

The review informing this paper examined 33 unique primary records through a structured search and primary-source verification process. It is not an exhaustive systematic review. Accordingly, we do not claim priority for multi-view classification, view attention, or overall foul-recognition performance. The minimal attention comparator reported below is a controlled negative ablation, not a reproduction of extended VARS or an architectural contribution.

### 2.2 Partial labels and imprecise supervision

Candidate-mass NLL has direct precedents in learning with multiple labels and partial-label learning. Jin and Ghahramani optimized the marginal likelihood over permissible labels [@jin2002learning]. Feng et al.'s classifier-consistent estimator is equivalent to candidate-mass NLL up to an additive constant under their formulation [@feng2020provably], and Lv et al. directly analyze the same maximum-likelihood loss [@lv2024whatmakes]. Imprecise Label Learning also maximizes marginalized likelihood in its partial-label case; its normalized-posterior EM update is gradient-equivalent in the same-input case, although its complete training recipe differs [@chen2024imprecise]. Cour et al. provide an earlier partial-label framework and clarify that set supervision alone does not guarantee latent-label recovery [@cour2011learning].

BoundaryVAR's 50/50 soft comparator is an average-candidate cross-entropy objective with established partial-label precedent [@lv2024robustness]. Hard boundaries select one element of each set. Adjacent severity intervals also connect to ordinal interval supervision, infimum losses, and ordinal partial-label methods [@antoniuk2016vshaped; @cabannes2020structured; @waes2026deepordinal]. BoundaryVAR uses no ordinal-distance, rank-consistency, or infimum-loss objective. Its offence-times-conditional-sanction probabilities are ordinary chain-rule factorization. We therefore present candidate-mass NLL and coherent factorization as established tools in a domain-specific controlled study.

### 2.3 Calibration, selective prediction, and human review

Temperature scaling and multiclass calibration evaluation are established [@guo2017calibration; @nixon2019measuring], as are confidence-based selective classification and learned rejection [@geifman2017selective; @geifman2019selectivenet]. FoulMFNet has already combined football foul recognition with calibration and disagreement-based review in a different dataset and label space [@xue2026foulmfnet]. Human-AI referee studies also caution that additional automated advice need not improve accuracy or confidence [@low2026timeadded]. Consequently, BoundaryVAR's raw-confidence AURC and seed ensembling are evaluation devices, not new selective-prediction methods or evidence of assisted-referee benefit. No human review experiment was conducted.

### 2.4 Viewpoint instability and event acquisition

Viewpoint can affect both decisions and certainty in officiating, but controlled human viewpoint experiments do not license causal claims from observational model subsets [@vater2024viewing]. Recent work on vision-language referee decisions decomposes decoding, frame, and view instability [@noworolnik2026referee]. The accessible full-text evidence for that record was limited in the project review, so we use it as contextual precedent rather than a basis for an exhaustive novelty claim.

SoccerNet's broader annotation infrastructure provides manually annotated event and replay resources [@deliege2021soccernet]. EventMiner instead uses official StatsBomb event semantics and data specifications to extract observed decisions with conservative unresolved cases [@statsbomb2019events; @statsbomb2019dataspec]. Its handling of provenance and redistribution follows the StatsBomb Public Data User Agreement and SoccerNet data-access conditions [@statsbomb2023agreement; @soccernetdataaccess].

## 3. Data and Label Policy

### 3.1 Action-level cohorts

The experimental unit is an action supplied with one or more clips. All views of an action remain in the same split, and split identities are match-disjoint. The usable manifest contains 3,588 actions from 355 matches and 8,197 clips. These are the current usable totals under the declared cohort policy, not a claim to reproduce every action in the original dataset release.

| Split | Actions | Matches | Clips | Clean | Severity 2 | Severity 4 | Between |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 2,881 | 282 | 6,534 | 2,340 | 401 | 44 | 96 |
| Validation | 410 | 45 | 968 | 325 | 62 | 8 | 15 |
| Locked test | 297 | 28 | 695 | 248 | 30 | 4 | 15 |
| **Total** | **3,588** | **355** | **8,197** | **2,913** | **493** | **56** | **126** |

The clean cohort contains No Offence, offence with severity 1, and offence with severity 3 or 5. Severity 2, severity 4, and `Between` are declared grey-area policies, not missing values. Combined-cohort training uses clean, severity-2, and severity-4 actions; `Between` is masked from every gradient update. The clean-only comparator trains on clean actions only and is interpreted as a different training-cohort policy rather than an equally trained combined-cohort method.

The validation clean cohort contains 34 No Offence and 291 offence actions. Its severity-2 endpoint contains 62 actions from 35 matches; severity 4 contains only eight actions. The locked-test support was fixed before evaluation: clean class counts are [22, 153, 68, 5] for No Offence, No Card, Yellow, and Red, and overall supervised support excluding `Between` is 282. Section 9 reports the predictions and metrics computed under the sealed protocol.

### 3.2 Joint labels and candidate sets

The four joint classes are indexed as follows:

0. No Offence
1. Offence - No Card
2. Offence - Yellow
3. Offence - Red

Offence and sanction targets remain distinct. No sanction is invented for No Offence. The annotation-derived joint candidate sets are:

| Annotation | Candidate indices | Training role |
|---|---|---|
| No Offence | `{0}` | Clean supervised |
| Offence, severity 1 | `{1}` | Clean supervised |
| Offence, severity 2 | `{1, 2}` | Boundary supervised |
| Offence, severity 3 | `{2}` | Clean supervised |
| Offence, severity 4 | `{2, 3}` | Boundary supervised |
| Offence, severity 5 | `{3}` | Clean supervised |
| Between | offence candidates `{0, 1}`; no joint target | Evaluation-only probabilities |

For a probability vector \(p\) and candidate set \(C\), joint candidate NLL is

\[
\ell_{\mathrm{set}}(p,C)=-\log\sum_{j\in C}p_j.
\]

For offence-only candidate sets, coherent factorization decomposes this quantity into a binary offence term and a conditional sanction-mass term. `Between` has unit binary candidate mass and zero binary set loss by construction. It has no sanction or joint training target and is never introduced as a third offence class.

The soft comparator assigns 0.5 mass to No Card and Yellow for severity 2 and 0.5 mass to Yellow and Red for severity 4. The hard comparator freezes severity 2 to No Card and severity 4 to Yellow. These mappings are fixed before outcomes and are not tuned after validation.

### 3.3 Historical reference

The preserved original run `original_studio_run_20260330_193632` used 2,340 training and 325 validation actions in a three-class setting that merged Yellow and Red sanctions. Its final validation results were:

| Metric | Historical value |
|---|---:|
| Accuracy | 0.59692 |
| Balanced accuracy | 0.39447 |
| Macro F1 | 0.37007 |
| No Offence recall | 0.0000 |
| Offence - No Card recall | 0.8750 |
| Offence - Card recall | 0.3084 |

These values are historical references from preserved code and checkpoints, not newly reproduced results from the rewritten implementation. The different label space also precludes treating them as a direct four-way controlled comparison. Their central relevance is the explicit No Offence failure despite nontrivial aggregate accuracy.

## 4. BoundaryVAR Model and Comparators

### 4.1 Frozen multi-view features

The controlled frozen-feature studies use `MCG-NJU/videomae-base` embeddings with 16 frames per clip at frame size 224. Each view produces a 768-dimensional feature. The locked-test extraction recipe pins backbone revision `dc740ceda42fce44faed2ea03c6d447db72f6af9`, uses the existing evaluation transform, and retains a float32 cache of shape [297, 4, 768]. No full-backbone performance claim is made: the adaptation study is compute-inconclusive.

Absent views are represented by an explicit validity mask, not by black frames or zero-valued visual inputs. The same mask governs pooling, per-view predictions, subset analysis, and disagreement calculations. Every action must have at least one valid view.

### 4.2 Masked max and coherent two-head prediction

For each valid view \(v\), the model applies a 768-to-128 linear projection, GELU activation, and dropout 0.1. Masked max pooling takes the elementwise maximum over valid projected views, with absent views set to negative infinity for pooling. A binary offence head and a three-class conditional sanction head operate on the pooled representation. The max-pooled model has 99,077 parameters.

Let \(q_0,q_1\) denote No Offence and Offence probabilities and \(r_0,r_1,r_2\) denote No Card, Yellow, and Red probabilities conditional on offence. The coherent joint distribution is

\[
p=(q_0,\;q_1r_0,\;q_1r_1,\;q_1r_2).
\]

The joint decision is the ordinary four-class argmax. The binary offence decision is offence when \(p_1+p_2+p_3\geq0.5\). Sanction loss applies only to offence candidates or offence hard labels. Per-view heads provide predictions for masked subset and Jensen-Shannon analyses.

### 4.3 Controlled alternatives

The direct-joint comparator replaces the two heads with a direct four-way softmax and hard-label cross-entropy. Its controls are fresh coherent two-head hard-label models; historical candidate runs are not used as direct-study controls.

The minimal view-attention comparator replaces masked max with a learned scalar content score \(a^Tz\) per view and normalized valid-view aggregation. Zero initialization makes its initial aggregation a uniform valid-view mean. It adds 128 parameters, from 99,077 to 99,205 (0.129%), which is a declared capacity confound. Projection, heads, initialization fingerprints, batches, dropout, and optimization budgets are matched within seed pairs. There is no third mean-pooling arm in that study.

The pooling comparison separately contrasts masked mean and masked max under candidate and soft supervision. Mean pooling divides the valid-view sum by the valid-view count. Class-weight studies fit weights from training actions only. Post-hoc thresholds and clean calibration are considered only in their declared validation studies and are excluded from the final frozen ensemble, which uses raw probabilities without calibration.

## 5. Training, Selection, and Statistical Evaluation

### 5.1 Controlled training chronology

The 66 completed controlled training runs are verified from the evidence chronology as follows:

| Study | Completed training runs | Seeds | Changed factor |
|---|---:|---|---|
| Initial supervision | 12 | 42, 43, 44 | Candidate, soft, hard, clean-only targets |
| Whole-joint binary offence weighting | 12 | 42, 43, 44 | Fit-only weights at whole-joint level |
| Binary-offence-component weighting | 12 | 42, 43, 44 | Weights isolated to offence loss |
| Fresh pooling comparison | 12 | 42, 43, 44 | Masked max versus mean |
| Direct-joint study | 6 | 42, 43, 44 | Two-head versus direct four-way |
| Minimal view-attention study | 6 | 42, 43, 44 | Masked max versus scalar attention |
| Direct-joint class weighting | 6 | 42, 43, 44 | Unweighted versus fit-only weighted direct loss |
| **Total** | **66** |  |  |

Post-hoc threshold, selector-replay, ensemble, selective-ranking, and EventMiner analyses required no additional training. The partial adaptation attempt completed three of six planned runs and is excluded from the total and from all performance contrasts. Smoke runs are pipeline validation and are also excluded.

The common frozen-head recipe uses 30 epochs, batch size 64, learning rate 0.001, weight decay 0.0001, deterministic training, and seeds 42, 43, and 44. The paired direct, attention, and direct-weighting studies use 1,080 updates per run. A fixed match-disjoint partition reserves 20% of training matches—56 of 282 matches, containing 593 actions—for calibration-related development; the main uncalibrated comparisons fit no temperatures or operating thresholds. Any class counts or weights are computed on the fit partition only.

Checkpoints are selected by minimum raw validation severity-2 joint candidate NLL, with strict improvement and the earliest epoch retained on ties. The selected checkpoint is restored for reporting. This common selector makes boundary probability quality the selection criterion and prevents clean metrics from becoming an after-outcome checkpoint-selection rule. A later selector-feasibility replay asked whether epochs could also satisfy a clean-safety conjunction and found zero eligible epochs in all three candidate/max histories.

Later paired studies audit initial-parameter hashes, batch-order fingerprints, projection/head initialization, global random-number generation, and dropout fingerprints as applicable. All comparisons use identical action identifiers within their study. Values from different studies are not pooled into a cross-study leaderboard because fresh controls and source revisions have distinct roles.

### 5.2 Metrics and guardrails

The primary supervision endpoint is mean severity-2 joint candidate NLL. Out-of-set error is the fraction of predictions whose argmax lies outside the annotation-derived candidate set; out-of-set probability mass is \(1-\sum_{j\in C}p_j\). Severity-4 and overall supervised candidate metrics are secondary. `Between` receives descriptive probability summaries only.

Clean safety reporting includes binary and joint balanced accuracy, macro F1, per-class recall, confusion matrices, joint NLL, multiclass Brier score, and raw-confidence calibration summaries. ECE and MCE use ten equal-width raw maximum-joint-confidence bins over [0,1], without fitted calibration. Offence and conditional-sanction metrics are reported where defined. No Offence and Red recalls receive explicit attention because aggregate scores can conceal their complete failure.

Selective prediction uses clean joint-error risk-coverage curves. Actions are ordered by descending maximum raw joint confidence. Exact confidence ties remain complete groups; no action-level tie breaking changes the curve. Starting from the origin (coverage 0, risk 0), each group boundary has coverage equal to selected actions divided by cohort support and risk equal to cumulative errors divided by selected actions. AURC is trapezoidal integration over the origin and all complete group boundaries. Lower AURC is better.

### 5.3 Match-cluster uncertainty

Actions from one match are correlated and are resampled together. Paired match-cluster bootstrap intervals share sampled rows across methods within each contrast. For multi-seed training contrasts, the delta is computed within each seed and then averaged equally over seeds. Undefined values remain undefined rather than being converted to zero.

Resample counts and multiplicity corrections are study-specific and frozen with each protocol. The component-weight study used 5,000 valid resamples for all 24 intervals. Pooling used 10,000 valid resamples for each of 45 selected-checkpoint and 45 final-epoch contrasts. Direct, attention, direct-weighting, ensemble, and selective-ranking reviews used 10,000 finite replicates. The selective-ranking co-primary contrasts used two-sided 97.5% Bonferroni percentile intervals. These intervals describe validation match sampling conditional on trained checkpoints; they omit training-seed and checkpoint-selection variability and are not population guarantees for future competitions.

## 6. Controlled Validation Results

### 6.1 Candidate sets versus soft supervision

The initial 12-run study supports the narrow severity-2 probability hypothesis but rejects any claim that clean safety was achieved.

| Validation result over three seeds | Candidate | Soft | Candidate-minus-soft contrast |
|---|---:|---:|---:|
| Mean severity-2 joint candidate NLL | 0.083544 | 0.091175 | 95% match-cluster interval [-0.010393, -0.004692] |
| Clean No Offence recall | 0 in every seed | 0 in every seed | No clean-safety improvement |
| Severity-2 support | 62 actions / 35 matches | 62 actions / 35 matches | Paired cohort |

Candidate mass assigns likelihood to the entire adjacent-sanction set without forcing uniform mass on each candidate. The observed NLL improvement is consistent with that distinction. It does not demonstrate recovery of a latent precise sanction, better clean classification, calibration, or deployment safety.

### 6.2 Weighting and operating-point corrections

Whole-joint binary offence weighting improved No Offence recall but severely degraded boundary probability quality. Across methods, clean binary No Offence recall improved by 0.156863-0.176471 while severity-2 NLL regressed by 0.199134-0.232424. Binary balanced-accuracy intervals crossed zero. For candidate supervision specifically:

| Candidate validation metric | Unweighted | Whole-joint weighted |
|---|---:|---:|
| Clean binary No Offence recall | 0 | 0.156863 |
| Binary balanced accuracy | 0.500000 | 0.524021 |
| Severity-2 joint candidate NLL | 0.083544 | 0.303815 |
| Severity-2 out-of-set error | 0 | 0.166667 |

All 12 matched pairs passed compatibility audits, and the correction was not promoted.

Isolating weights to the binary offence component left conditional sanction losses unweighted. Candidate No Offence recall increased to 0.176471 and binary balanced accuracy to 0.530962, while joint balanced accuracy changed from 0.298948 to 0.306610 and macro F1 from 0.278689 to 0.290000. These gains did not satisfy the preregistered severity gates:

- Severity-2 NLL changed from 0.083544 to 0.310554; the paired 95% interval for the increase was [0.177687, 0.282106].
- Out-of-set error changed from 0 to 0.161290; the paired 95% interval was [0.090476, 0.241935].

The component-only correction was therefore rejected and did not proceed to calibration.

A six-checkpoint post-hoc threshold study froze thresholds on clean calibration data before accessing validation outcomes. For candidate supervision, binary No Offence recall increased from 0 to 0.480392 and binary balanced accuracy from 0.500000 to 0.608466, with a 95% match-cluster interval of [0.052390, 0.160438] for the balanced-accuracy change. However, both severity-2 binary-offence and gated-joint out-of-set errors increased from 0 to 0.268817, with delta interval [0.179478, 0.358984]. These two errors are identical by construction under the coherent gate. Candidate NLL was unchanged because only the decision rule changed. The severity guardrail failed, so both binary thresholding and gated joint decisions were rejected.

Across these matched studies, increased No Offence recall co-occurred with worse severity-2 probability and out-of-set metrics. This association does not establish a general causal trade-off or explain why the failures occurred. Aggregate balanced-accuracy gains do not override failed severity gates.

### 6.3 Pooling and checkpoint selection

The fresh pooling study trained max and mean arms for candidate and soft supervision with matched initialization and batch order. Under candidate supervision:

| Candidate validation metric | Max | Mean |
|---|---:|---:|
| Clean binary No Offence recall | 0 | 0 |
| Clean joint No Offence recall | 0 | 0 |
| Binary balanced accuracy | 0.500000 | 0.500000 |
| Clean joint balanced accuracy | 0.298948 | 0.285082 |
| Clean joint macro F1 | 0.278689 | 0.265379 |
| Severity-2 joint candidate NLL | 0.083544 | 0.082377 |
| Severity-2 decision errors | 0 | 0 |

The mean-minus-max severity-2 NLL interval was [-0.009304, 0.006681], failing the frozen non-regression requirement. Nine of 16 candidate gate checks failed, and mean pooling was rejected. Final-epoch sensitivity was hypothesis-generating only: candidate mean joint No Offence recall reached 0.078431, while severity-2 NLL worsened from 0.082377 at selected checkpoints to 0.160806 at final checkpoints. It cannot reverse the selected-checkpoint decision.

The checkpoint-selector feasibility replay audited all 90 epoch records across three candidate/max histories, using a 0.01 per-seed severity-2 NLL allowance. Seeds 42, 43, and 44 each had zero eligible epochs under the frozen conjunction. The selector family was closed without fallback epochs, margin tuning, or promotion.

### 6.4 Direct joint prediction and minimal attention

Both studies used six fresh paired runs, three seeds, 30 epochs, 1,080 updates, and strict severity-2 selection. Their primary deltas are reported only against their own fresh controls.

| Study | Mean primary delta | Paired 95% match-cluster interval | Decision |
|---|---:|---:|---|
| Direct four-way minus coherent two-head control | +0.008945836790118436 | [0.0033203777702541996, 0.014491552145376006] | Reject |
| Attention minus candidate/max | +0.00779520715437701 | [0.0008104503279133032, 0.014435488343249087] | Reject |

Direct four-way prediction worsened severity-2 NLL in every seed. Mean joint balanced accuracy was 0.275432 for direct versus 0.284734 for control, and mean joint macro F1 was 0.248465 versus 0.264861; both safety gates failed. Binary balanced accuracy was 0.5 and offence recall 1 in both arms. All per-seed non-regression deltas for No Offence, Red, and severity-2 out-of-set error were zero, but both arms retained zero No Offence and Red recall. Equality at zero is not adequate absolute performance.

Attention worsened severity-2 NLL in two of three seeds and overall. Mean joint balanced accuracy was 0.291388 for attention versus 0.298495 for max, and mean macro F1 was 0.272510 versus 0.278947; both gates failed. Attention retained zero No Offence and Red recall in every seed. Its exported weights cover 410 validation actions and 1,640 descriptive rows: 291 actions had two views, 90 had three, and 29 had four. These weights are descriptive aggregation coefficients, not causal importance measures or camera recommendations.

### 6.5 Direct-model class weighting

The final controlled weighting study used six fresh direct-model runs. Fit-only class counts [258, 1359, 581, 16] produced normalized inverse-frequency weights [369/172, 123/302, 1107/1162, 34.59375]. The objective was \(\sum w\,\mathrm{CE}/\sum w\), and checkpoint selection remained unweighted.

Weighted-minus-unweighted severity-2 NLL increased by 0.19069350926223808 on average, with a 95% match-cluster interval of [0.15550678158654022, 0.2342300731408943]. Severity-2 out-of-set error regressed in every seed: weighted values were 0.129032, 0.145161, and 0.112903 versus zero for each control.

Weighting improved mean joint balanced accuracy by 0.0499377 and macro F1 by 0.0807303, and weighted joint No Offence recall was 0.205882 in every seed. Nevertheless, binary balanced accuracy decreased by 0.0134256, binary offence recall decreased by 0.0366552, Red recall remained zero, and all three boundary out-of-set gates failed. Five failed safety gates plus the primary NLL regression require rejection despite the joint-metric improvements. This completes the essential frozen-feature model comparison table.

### 6.6 Full-backbone adaptation remains compute-inconclusive

The adaptation protocol planned three paired seeds comparing full VideoMAE adaptation with a fresh frozen control under candidate supervision and identical 1,144-update budgets. A full-cohort T4 smoke consumed 0.897358 T4-hours, reached 1.81 GiB peak adapted GPU memory, and projected 20.594004 T4-hours for six runs including 15% contingency.

The scientific study completed frozen/42, adapted/42, and frozen/43. Lightning stopped during adapted/43 and refused a restart for insufficient balance, leaving adapted/43 and both seed-44 runs incomplete. The recorded conservative allocation proxy was 9.739947 hours, below the 48-T4-hour cap. Paired/bootstrap tables are empty and all 16 gates are incomplete. The outcome is **INCONCLUSIVE_COMPUTE**: adaptation is neither accepted nor rejected, and no adaptation performance contrast is reported.

## 7. Multi-View Subsets, Ensembles, and Selective Ranking

### 7.1 Exhaustive masked view subsets

For each action with \(V\) available views, the view analysis evaluates every non-empty subset, \(2^V-1\), under the same masking and pooling rules. The exhaustive analysis scored 1,938 correlated subset predictions per run for each of six candidate/soft runs and reproduced their full-view predictions.

All-available-view predictions had lower NLL than mean single-view and leave-one-out subsets in every scored cohort and seed. Subset instability and raw confidence showed descriptive clean-cohort selective-prediction promise, whereas offence Jensen-Shannon disagreement was weak. These subset rows are correlated observations within actions and matches. The analysis did not provide match-cluster view-effect intervals and does not establish significant causal view effects, necessary-camera rules, or acquisition recommendations.

### 7.2 Fixed-checkpoint seed ensemble

The ensemble review combined the three completed fresh candidate/max selected checkpoints from the pooling study, seeds 42, 43, and 44, with equal arithmetic weights over raw coherent probabilities. The only changed factor was probability aggregation across training seeds. No retraining, threshold tuning, calibration, or incomplete adaptation output was used.

The primary endpoint was clean joint-error AURC over 325 validation actions from 45 matches. The registered contrast was ensemble AURC minus the arithmetic mean of the three individual AURCs.

| Candidate model | Clean joint-error AURC |
|---|---:|
| Seed 42 individual | 0.33015099065327164 |
| Seed 43 individual | 0.39142361939412457 |
| Seed 44 individual | 0.37180001796641765 |
| Arithmetic individual mean | 0.364458209337938 |
| Three-seed ensemble | 0.34841088550398513 |

The ensemble-minus-mean delta was -0.016047323833952853, with a paired match-cluster 95% interval of [-0.02435121521396623, -0.007468822881307864] using 10,000 resamples. The frozen ranking hypothesis was supported, and a deterministic repeat byte-matched every deterministic scientific artifact.

Absolute safety outcomes remained poor. Clean binary balanced accuracy was 0.5; binary and joint No Offence recall and Red recall were zero. Severity-2 candidate NLL was 0.083340581903209 with out-of-set error zero over 62 actions. Severity-4 out-of-set error was 0.5 over only eight actions. Overall supervised candidate NLL over 395 clean, severity-2, and severity-4 actions was 0.8186015962395482 for the ensemble versus an individual mean of 0.8317450829977086. The resulting -0.01314348675816035 gap is descriptive Jensen concavity, not an independent improvement test.

### 7.3 Co-primary selective-ranking signals

A subsequent CPU-only review used the same frozen ensemble and common saved errors to compare offence Jensen-Shannon disagreement and subset instability against maximum-confidence ranking. Both co-primary contrasts used 97.5% Bonferroni match-cluster intervals, 10,000 finite replicates, and identical complete-tie AURC rules.

| Ranking signal | AURC | Delta versus confidence | 97.5% interval | Decision |
|---|---:|---:|---:|---|
| Maximum-confidence baseline | 0.34841088550398513 | — | — | Reference |
| Offence Jensen-Shannon disagreement | 0.4723601402881539 | +0.12394925478416874 | [0.030087456702946356, 0.21728936889252726] | Reject |
| Subset instability | 0.33497696175754543 | -0.013433923746439702 | [-0.052017476200746655, 0.024549253677123177] | Inconclusive |

Offence disagreement significantly worsened ranking under the registered improvement hypothesis. The subset-instability interval includes both improvement and regression. Classification and NLL were unchanged. Because these analyses reuse validation predictions for development, they are not independent confirmation. No workload-saving, reviewer-accuracy, calibration, or promotion claim follows.

## 8. EventMiner: Secondary Acquisition and Governance

EventMiner addresses a separate systems problem: constructing auditable observed-decision metadata while keeping label semantics, unresolved cases, provenance, and rights explicit. It is secondary to the BoundaryVAR model study and supplies no model-performance evidence.

The original three-match pilot used StatsBomb matches 3930158, 3857271, and 3869685 at pinned upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. It produced 102 foul roots: 95 supervised observed decisions and seven unresolved advantage cases. Supervised outcomes were 83 No Card, 11 Yellow, and one Red. All 14 independent UUID-keyed source assertions and all schema and cross-record validators passed. Two independent output directories produced byte-identical scientific exports after canonicalizing declared run-specific provenance fields.

The World Cup 2022 scale-up processed all 64 selected matches at the same pinned commit. It produced 1,775 foul roots and exported 1,594 supervised observed decisions: 1,420 No Card, 173 Yellow, and one Red. It retained 181 unresolved records. Exclusion reasons can co-occur: 178 advantage callbacks were unverifiable, three records had inconsistent foul-won evidence, and one unsupported raw Second Yellow remained unresolved. All 64 per-match audits and eight automatic audit groups passed; deterministic repeat exports byte-matched.

The international expansion then processed 397 unique matches across 13 seasons from the FIFA World Cup, Women's World Cup, UEFA Euro, and CopaAmerica. This cohort contains the original 64 World Cup 2022 matches and 333 additional matches. Starting from 65 pre-cached matches—the 64 World Cup matches and pilot match 3930158—the pipeline downloaded 332 new event files totaling 1,003,601,102 bytes, below the 2 GiB cap; total selected event JSON occupied 1,206,033,205 bytes. It produced 10,639 foul roots and exported 9,488 supervised observed decisions: 8,515 No Card, 954 Yellow, and 19 Red, with 1,151 unresolved records. All 397 per-match audits and all eight automatic audit groups passed, as did the fixed pilot and 64-match World Cup regressions. Independent reviewer `agent-65` returned **GO**. The r1/r2 `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json` were byte-identical, with matching normalized provenance. Final artifacts are `artifacts/eventminer/statsbomb-international-tournaments-final-r1` and `artifacts/eventminer/statsbomb-international-tournaments-final-r2`.

Across the pilot, World Cup, and international cohorts, these labels are referee decisions as recorded by StatsBomb. They are not official-match-report truth, independent foul truth, or MVFouls-equivalent borderline severity, and they supply no No Offence or `Between` labels. No No Offence label is inferred from the absence of an event. No video was extracted, and metadata access does not grant matching-video rights. Raw and derived artifacts remain local and rights-gated. The expansion was not used in the 66 controlled training runs and supplies no downstream learning evidence.

An all-open inventory separately discovered 24 competitions, 80 competition-season entries, and 3,961 unique matches without dropping a discovered match. Exact selected event JSON totals 11,992,414,828 bytes (11.992 GB), with a projected selected cache of 12,001,954,037 bytes including metadata. The 397-match international cohort is a selected subset within this broader inventory; its 333 matches beyond World Cup 2022 are not additional to the 3,961 total. The inventory launched no full event download and is not a downloaded video-training corpus.

Any future EventMiner pretraining experiment must be a separate controlled factor with matched architecture, optimization, downstream actions, seeds, calibration, and selection. Canonical match-overlap checks must exclude external matches overlapping locked MVFouls validation or test. Until such a study exists, EventMiner's contribution is deterministic acquisition, conservative exclusion, repeatability, provenance, and governance.

## 9. Sealed Test Protocol and Results

### 9.1 Status and final methods

The frozen test was evaluated once at `artifacts/locked-test/evaluations/boundaryvar-final-20261216`. The sealed receipt records one feature extraction, one model invocation per checkpoint, and passed deterministic recomputation. Independent reviewer `agent-62` returned final **GO**. The analysis and deterministic-recompute reports agree on both co-primary outcomes. No retraining, model selection, calibration, or additional tuning followed the test outcomes.

The final registry contains six selected checkpoints from the fresh pooling study:

| Method | Seed 42 epoch | Seed 43 epoch | Seed 44 epoch |
|---|---:|---:|---:|
| Candidate/max | 17 | 30 | 20 |
| Soft/max | 28 | 30 | 20 |

The candidate and soft ensembles are equal arithmetic means of their three raw coherent four-class probability vectors in float64. There is no fitted calibration and no additional renormalization beyond arithmetic averaging. Individual candidate models enter the second co-primary contrast and per-seed reports; individual soft models enter their ensemble and descriptive reports. Joint decisions use ordinary argmax with lowest-index exact-tie behavior, and binary offence is predicted when classes 1 through 3 sum to at least 0.5. Confidence is maximum raw joint probability.

### 9.2 Fixed test support and execution boundary

The test manifest contains 297 actions from 28 matches and 695 clips, exactly match-disjoint from training and validation. Its fixed cohort supports are:

| Cohort | Actions | Matches | Clips | Role |
|---|---:|---:|---:|---|
| Clean | 248 | 28 | 582 | Safety and H2; class support [22, 153, 68, 5] |
| Severity 2 | 30 | 16 | 68 | H1; candidate set `{1,2}` |
| Severity 4 | 4 | 4 | 10 | Secondary candidate evaluation |
| Between | 15 | 12 | 35 | Descriptive probabilities only |
| Overall supervised | 282 | — | — | Excludes Between |

The approved sealed CPU evaluation extracted the pinned frozen features once, invoked each of the six checkpoints once with batch size 64, froze six float64 prediction files, formed the two ensembles, and performed one analysis plus deterministic numerical recomputation from those saved predictions within the same sealed evaluation. The backbone executed from a pinned local snapshot in offline mode. Training, calibration, checkpoint overrides, alternate cohorts, limits, resume, device changes, and additional feature/model invocations were prohibited. Post-sealing verification was hash-only.

Before evaluation, independent approval bound the immutable configuration, implementation and dependency records, input hashes, environment, raw-file registry, extraction recipe, passed audit, and passed synthetic non-test smoke. The pre-outcome audit included six validation-only checkpoint replays with maximum absolute probability tolerance \(10^{-5}\) and exact decisions; it computed no test features, predictions, metrics, or outcomes. The completed evaluation satisfied the provenance, alignment, extraction, replay, completeness, and bootstrap requirements.

### 9.3 Two co-primary hypotheses

**H1: boundary probability quality.** The endpoint is mean severity-2 joint candidate NLL over 30 actions from 16 matches. The contrast is candidate-ensemble NLL minus soft-ensemble NLL; negative favors candidate supervision.

**H2: fixed-seed selective ranking.** The endpoint is clean joint-error AURC over 248 actions from 28 matches. The contrast is candidate-ensemble AURC minus the arithmetic mean of the three individual candidate AURCs; negative favors ensembling. AURC uses descending maximum confidence, complete exact-tie groups, the zero origin, and trapezoidal integration.

The hypotheses are independent. Neither can rescue the other, and there is no composite acceptance decision.

A single `numpy.random.default_rng(20261220)` first draws severity-2 match-cluster indices with shape (10000,16), then clean match-cluster indices with shape (10000,28). Match IDs are sorted as Unicode, and every method within a hypothesis uses identical sampled rows. Each hypothesis requires 10,000 finite replicates. Both intervals are two-sided Bonferroni-adjusted 97.5% percentile intervals using linear quantiles [0.0125, 0.9875].

For each hypothesis independently:

- **ACCEPT** if delta < 0 and the interval upper bound < 0.
- **REJECT** if delta > 0 and the interval lower bound > 0.
- **INCONCLUSIVE** for every other complete valid result.
- **INVALID** for any audit, provenance, alignment, extraction, prediction, replay, completeness, or bootstrap failure.

### 9.4 Co-primary sealed-test outcomes

Both frozen co-primary rules returned ACCEPT independently. H1 used 30 severity-2 actions from 16 matches; H2 used 248 clean actions from 28 matches. The single RNG drew H1 resamples before H2 resamples, and each hypothesis produced 10,000 finite replicates.

| Co-primary field | H1: severity-2 NLL | H2: clean AURC |
|---|---|---|
| Candidate ensemble | 0.06436207035053663 | 0.3243821978298071 |
| Comparator | Soft ensemble: 0.07418671439486887 | Individual mean: 0.34509144181570983 |
| Candidate-minus-comparator delta | -0.00982464404433224 | -0.020709243985902737 |
| 97.5% Bonferroni interval | [-0.016587395362002755, -0.0035563907834354506] | [-0.03509884190150782, -0.006601003622662588] |
| Finite bootstrap replicates | 10,000 | 10,000 |
| Hypothesis decision | **ACCEPT** | **ACCEPT** |

The individual candidate AURCs were 0.28855485661980307 for seed 42, 0.37728977122505725 for seed 43, and 0.3694296976022693 for seed 44. Their arithmetic mean was 0.34509144181570983. H2 therefore supports the fixed three-seed probability ensemble relative to this individual-mean reference; it does not show that ensembling outperforms every individual checkpoint.

### 9.5 Clean-class safety and confusion matrices

The clean cohort contains 248 actions with class support [22, 153, 68, 5]. Both ensembles predicted every action as an offence at the binary threshold: binary accuracy was 0.9112903225806451, but No Offence recall was 0/22, offence recall was 226/226, and balanced accuracy was 0.5. The high binary accuracy therefore reflects complete offence prediction, not balanced offence recognition.

| Clean test metric | Candidate ensemble | Soft ensemble |
|---|---:|---:|
| Binary accuracy | 0.9112903225806451 | 0.9112903225806451 |
| Binary balanced accuracy | 0.5 | 0.5 |
| Binary No Offence recall | 0/22 | 0/22 |
| Binary Offence recall | 226/226 | 226/226 |
| Joint accuracy | 0.5766129032258065 | 0.5766129032258065 |
| Joint balanced accuracy | 0.3174019607843137 | 0.30718954248366015 |
| Joint macro F1 | 0.291301775147929 | 0.28578819233110164 |
| No Offence recall | 0/22 | 0/22 |
| No Card recall | 0.6666666666666666 | 0.6993464052287581 |
| Yellow recall | 0.6029411764705882 | 0.5294117647058824 |
| Red recall | 0/5 | 0/5 |
| Joint NLL | 0.9633204409746059 | 0.9499184118651435 |
| Multiclass Brier score | 0.5383157734858836 | 0.528098498725932 |
| Raw ten-bin ECE | 0.02844264002959731 | 0.02559342745143852 |
| Raw ten-bin MCE | 0.14718085301545714 | 0.38292210703326846 |

The joint confusion matrices below use actual-class rows and predicted-class columns in the order No Offence, No Card, Yellow, Red:

| Actual class | Candidate ensemble | Soft ensemble |
|---|---|---|
| No Offence | [0, 15, 7, 0] | [0, 15, 7, 0] |
| No Card | [0, 102, 51, 0] | [0, 107, 46, 0] |
| Yellow | [0, 27, 41, 0] | [0, 32, 36, 0] |
| Red | [0, 3, 2, 0] | [0, 3, 2, 0] |

Thus, no No Offence action was recovered by either ensemble, and no Red action was predicted as Red. Relative to soft supervision, candidate supervision moved five actual-Yellow actions from predicted No Card to correct Yellow, while moving five actual-No-Card actions in the opposite direction. These descriptive differences and the raw ECE/MCE values do not establish general referee accuracy or calibrated deployment probabilities. No temperature or operating threshold was fitted.

### 9.6 Secondary test outcomes and complete curves

| Test reporting field | Candidate ensemble | Soft ensemble |
|---|---|---|
| Severity-2 NLL / out-of-set error | 0.06436207035053663 / 0/30 | 0.07418671439486887 / 0/30 |
| Severity-4 NLL / out-of-set error | 0.6412937659607547 / 2/4 | 0.6500385096122586 / 2/4 |
| Overall supervised NLL over 282 | 0.8631188175037638 | 0.8525018496909599 |
| Between mean probabilities | [0.08398059266080884, 0.5312318417090293, 0.3756768517372767, 0.009110713892885092] | [0.09101704579252846, 0.5428415282744946, 0.3470293574885748, 0.0191120684444023] |
| Complete clean risk-coverage curve | 249 points; AURC 0.3243821978298071; full-coverage risk 0.42338709677419356 | 249 points; AURC 0.30612204239639446; full-coverage risk 0.42338709677419356 |

`Between` vectors are descriptive means in the class order No Offence, No Card, Yellow, Red; correctness metrics are undefined for that cohort. Each complete risk-coverage curve starts at (coverage 0, risk 0) and ends with 105 errors among 248 actions. The soft-ensemble AURC and overall/clean probability metrics are descriptive and cannot rescue or reverse either co-primary decision.

Both ACCEPT decisions concern narrow contrasts. Absolute No Offence recall 0/22 and Red recall 0/5 prevent model promotion or deployment. Selective curves do not measure reviewer workload or assisted-decision accuracy.

## 10. Discussion

The central empirical result is a separation between boundary probability quality and clean decision safety. The frozen H1 rule returned ACCEPT in the sealed test: candidate-ensemble severity-2 NLL was 0.06436207035053663 versus 0.07418671439486887 for soft supervision, with an entirely negative 97.5% interval. Yet both ensembles classified no clean No Offence or Red action correctly, and both predicted every clean action as an offence at the binary threshold. Identical joint accuracy of 0.5766129032258065 and binary accuracy of 0.9112903225806451 therefore coexist with joint balanced accuracy near 0.31 and binary balanced accuracy of 0.5. This makes the label-policy result useful without making the classifier promotable and demonstrates why clean per-class recall and boundary out-of-set errors must accompany a partial-label objective.

The correction studies constrain interpretation. Whole-joint and offence-component weighting increased No Offence exposure alongside worse boundary NLL and out-of-set behavior; this observed association does not establish a general causal trade-off. Thresholding produced a larger binary balanced-accuracy gain but the same boundary failure. Mean pooling failed most candidate gates. Direct four-way prediction and minimal attention worsened their fresh-control severity-2 endpoints and failed joint safety gates. Direct-model weighting improved some joint metrics but regressed binary offence, boundary NLL, and out-of-set decisions. The appropriate conclusion is not that every possible remedy has been exhausted; it is that these preregistered corrections failed under matched conditions.

The fixed-seed ensemble provides a narrower positive result. Averaging probabilities improved clean-error ranking relative to the individual mean on validation, and the frozen H2 rule returned ACCEPT in the sealed test with ensemble AURC 0.3243821978298071 versus mean individual AURC 0.34509144181570983 and an entirely negative 97.5% interval. The improvement coexists with absolute No Offence recall 0/22 and Red recall 0/5. AURC measures ordering quality under a specified confidence rule; it does not make raw probabilities calibrated or establish a safe coverage threshold. The validation rejection of offence Jensen-Shannon ranking further shows that a semantically plausible disagreement signal can be actively worse than confidence. Subset instability remains unresolved rather than being presented as a negative or positive result.

Full-backbone adaptation is a different kind of unresolved result. Compute exhaustion left the pairing incomplete, so no performance direction can be inferred. Likewise, the external architectural literature supplies context but not a controlled ranking against this study's frozen features and label policy.

EventMiner broadens the work from model evaluation to data governance. Its conservative unresolved records and rights gates are important because an automatically extracted referee decision is still an observed decision, and event metadata does not confer video rights. The 397-match international expansion demonstrates pipeline behavior, auditability, and deterministic repeatability across four tournament families, including 333 matches beyond the original World Cup cohort. It does not establish downstream learning benefit, improve the reported model outcomes, or alter the 66-run controlled training chronology.

## 11. Limitations, Ethics, Rights, and Reproducibility

### 11.1 Scientific limitations

- **Validation reuse and one sealed split.** Model and checkpoint choices used validation repeatedly across development. Ensemble and selective-ranking results are development evidence, not independent confirmation. The completed sealed evaluation tests the frozen contrasts once on the held-out MVFouls split; it does not erase adaptive development or provide replication on a new competition or dataset.
- **Small correlated cohorts.** Severity 4 has eight validation actions and four test actions; Red has five test actions. Match-cluster intervals are essential, and tiny-class estimates remain unstable. Bootstrap intervals are conditional on trained checkpoints and omit training-seed and checkpoint-selection variability.
- **Three training seeds.** Seeds 42, 43, and 44 support paired controlled comparisons but do not characterize the full distribution of training outcomes.
- **Frozen representations.** The main conclusions concern lightweight heads over frozen VideoMAE features. Domain-pretrained features and full adaptation may behave differently, but adaptation is compute-inconclusive and no such effect is claimed.
- **Annotation-derived candidate sets.** Candidate sets encode the declared label policy, not an estimated annotator posterior or guaranteed latent-label generation process. Partial-label consistency results from other generation models do not transfer automatically.
- **Unevaluated Between semantics.** `Between` lacks a joint training target and receives descriptive probabilities only. No binary candidate-mass improvement can be claimed when its binary mass is one by construction.
- **Observational views.** View subsets and attention weights are correlated model outputs, not randomized camera interventions. They cannot identify causal view importance.
- **Uncalibrated operating points.** The sealed test used raw probabilities without temperature fitting or threshold selection. Raw ten-bin ECE and MCE are descriptive summaries; they do not establish calibrated four-way probabilities, safe coverage, or deployment readiness.
- **No assisted-human study.** AURC, confidence, and disagreement do not estimate reviewer accuracy, decision time, automation bias, workload, or trust.
- **Supplied clips only.** The system classifies supplied action clips. Full-match event detection, real-time operation, and end-to-end refereeing are outside the evaluated task.

### 11.2 Ethics and deployment boundaries

Foul and sanction decisions can affect players, teams, and match outcomes. A model with zero No Offence recall can systematically convert non-offences into offences under an offence-based gate, while zero Red recall can miss the most severe sanctions. These failures must remain visible even if a co-primary endpoint succeeds. Selective prediction may prioritize cases for future study, but the present experiments do not establish safe abstention or a beneficial human-AI workflow.

Any future human study should measure decision accuracy, class-specific errors, review time, disagreement, automation bias, and behavior across matches and competitions. Deployment would additionally require calibrated artifacts, operating policies, monitoring, and evidence under the actual input distribution. Neither the validation studies nor the completed sealed test establishes those conditions.

### 11.3 Data rights and attribution

StatsBomb event data are used under attribution and the Public Data User Agreement [@statsbomb2023agreement]. Raw upstream JSON, source-fact fixtures, and derived annotations remain local unless the applicable terms or written permission permit redistribution. The agreement's accuracy and completeness limitations also reinforce the distinction between observed decisions and independent truth.

SoccerNet video access is subject to its data-access conditions and underlying media rights [@soccernetdataaccess]. A paper or presentation clip statement is not general redistribution permission. Public media require appropriate rights and hash records. EventMiner metadata access grants no matching-video rights; no video was extracted in its metadata studies. The manuscript supplies aggregate results and protocol records without redistributing clips, upstream JSON, or derived restricted annotations.

### 11.4 Reproducibility record

The canonical validation source is `docs/research/evidence.md`; methodology is governed by `docs/research-roadmap.md`, and claim boundaries by `docs/research/boundaryvar-review/positioning.md`. The sealed-test numerical source is `artifacts/locked-test/evaluations/boundaryvar-final-20261216/analysis/locked_test_report.json`, with an independent deterministic recomputation under `recompute/`. The related-work review contains 33 unique primary records and preserves its search and screening log. It is structured and reproducible but not exhaustive.

Controlled runs retain explicit experiment and run identifiers, seeds, split and cache provenance, source and configuration hashes, selected checkpoints, prediction exports, and comparison reports. The pooling study used source revision `5ccb2391b66c312e70b112e4d787e2e3f0d1a822`; the locked-test registry binds its six checkpoint and prediction hashes. The final protocol's canonical SHA256 is `4a9d80c86f7716189e73d2de599f51c192700758f382c526ca832cd26dfbd239`. Ensemble and selective reviews used deterministic repeats, and direct, attention, and direct-weighting studies reported zero replay errors for all six runs.

EventMiner's international expansion uses the same pinned StatsBomb commit, commit-bound source hashes, and explicit download accounting. Its inventory is `artifacts/eventminer/statsbomb-international-tournaments-inventory/inventory.json`; the canonical final r1/r2 directories contain byte-identical scientific exports and matching normalized provenance. All 397 per-match audits and eight audit groups passed, and independent reviewer `agent-65` returned **GO**. Raw and derived artifacts remain local and rights-gated.

The final test was executed as a single sealed CPU run with an immutable configuration, raw-file registry, pinned backbone snapshot, validation-only replay audit, synthetic non-test smoke, independent approval, atomic output receipt, and hash-only verification. Its receipt records one feature extraction, one model invocation per checkpoint, and passed deterministic recomputation; independent reviewer `agent-62` returned final **GO**. These controls support computational reproducibility; they do not substitute for external dataset replication or independent human evaluation.

## 12. Conclusion

BoundaryVAR evaluates how adjacent-sanction supervision and selective prediction behave under explicit clean-class and boundary-safety requirements. Candidate-mass supervision improved validation severity-2 NLL over matched soft targets, but the initial models' zero No Offence recall prevented a clean-safety claim. Sixty-six completed controlled training runs document both this narrow positive result and the failure of several plausible corrections. Fixed-seed ensembling improved its registered validation AURC contrast, while offence disagreement worsened ranking and subset instability was inconclusive. Full-backbone adaptation remains compute-inconclusive. EventMiner supplies a secondary, deterministic, rights-governed metadata pipeline rather than independent labels or model-performance evidence.

Both frozen directional rules returned ACCEPT in the single sealed test. Candidate supervision reduced severity-2 ensemble NLL by 0.00982464404433224 relative to soft supervision, with 97.5% interval [-0.016587395362002755, -0.0035563907834354506]. The candidate ensemble reduced clean AURC by 0.020709243985902737 relative to the individual mean, with 97.5% interval [-0.03509884190150782, -0.006601003622662588]. Both results had 10,000 finite match-cluster replicates. Nevertheless, both ensembles retained No Offence recall 0/22, Red recall 0/5, and binary balanced accuracy 0.5. These absolute failures prevent promotion and deployment. The completed evidence supports a controlled label-policy and safety study; it does not establish an autonomous referee, a new learning or attention method, general referee accuracy, calibrated operation, reviewer benefit, full-match detection, state-of-the-art recognition, or deployment readiness.

## Author completion notes

- Replace `[Author name]` and add affiliations, contact details, author contributions, funding, conflicts of interest, and acknowledgments as applicable.
- Select a venue and apply its required manuscript, citation, table, figure, supplementary-material, and data-availability formats. No venue template has been applied to this draft.
- Complete full author-roster and remaining bibliographic-field verification against primary sources before submission; retain the stable identifiers already recorded in `paper/references.bib`.
- Preserve both sealed co-primary outcomes independently and keep the absolute 0/22 No Offence and 0/5 Red recalls prominent in submission formats and summaries.
- Add only rights-cleared figures or media with provenance and hashes. Confirm redistribution permission for any StatsBomb-derived material or SoccerNet media.
- If a broader literature claim is desired, conduct and document a fuller systematic review; the current 33-record structured review does not support exhaustive-coverage wording.

# Research roadmap

## Recommendation: BoundaryVAR

**BoundaryVAR** is a label-policy and uncertainty study of multi-view foul decisions, not a claim of architectural novelty. Its contribution must come from controlled use of ambiguous severity annotations, calibrated four-way decisions, and view evidence. A systematic literature review remains necessary for any future exhaustive or publication-grade priority claim; the completed structured review and its limitations are recorded in `docs/research/boundaryvar-review/`. Relevant crowded directions include [VARS](https://arxiv.org/html/2304.04617v1), [extended VARS](https://arxiv.org/html/2407.12483), and recent SoccerNet challenge systems. The review confirms that candidate-mass NLL is an established partial-label objective; potential novelty lies in the integrated referee label-policy, safety evaluation, and view analysis rather than the loss itself.

### Frozen manifests and supervision

Build manifests before training and keep every view of an action together. Report action, match, and view counts for `clean`, `severity_2`, `severity_4`, and `between`, plus every exclusion. The protocol clean counts are 2,340 train, 325 validation, and 248 test. Test manifests may be constructed for later locked evaluation, but building them is not model evaluation.

Use the joint labels exactly:

1. `No Offence`
2. `Offence - No Card`
3. `Offence - Yellow`
4. `Offence - Red`

Train a binary offence head and a conditional three-class sanction head. Their four joint probabilities are `p(No Offence)` and `p(Offence) × p(sanction | Offence)`. Apply sanction loss only to offences; never invent a sanction for No Offence.

| Annotation | Joint candidate indices |
|---|---|
| No Offence | `{0}` |
| Offence, severity 1 | `{1}` |
| Offence, severity 2 | `{1, 2}` |
| Offence, severity 3 | `{2}` |
| Offence, severity 4 | `{2, 3}` |
| Offence, severity 5 | `{3}` |

Candidate-set NLL is `-log(sum(p[j] for j in candidate_set))`. `Between` retains offence candidate set `{0, 1}` and is **eval-only**: its binary candidate mass is always one, its binary set loss is zero, and it has no sanction or joint training target. Explicitly mask it from every gradient update rather than treating it as a third offence class.

### Primary question and matched baselines

**Primary hypothesis:** on identical clean + severity-2 + severity-4 training actions, candidate-set supervision improves severity-2 joint candidate NLL over 50/50 soft targets without degrading clean safety metrics. Severity-2 joint candidate NLL is the primary validation endpoint; severity-4 and other grey results are secondary.

Keep backbone, frames, augmentation, optimization budget, manifests, view masks, and validation selection fixed across methods:

1. **Candidate set:** the joint candidate-set NLL above.
2. **50/50 soft:** severity 2 splits joint target mass equally across No Card/Yellow; severity 4 splits it equally across Yellow/Red.
3. **Hard boundary:** use one frozen lower-severity mapping: severity 2 → No Card and severity 4 → Yellow.
4. **Clean-only:** exclude severity 2/4 and Between from training. Compare it on the shared clean cohort, not as an equally trained combined-cohort method.

Do not add an explicit five-state classifier or tune boundary mappings after viewing results. Fit temperatures and numerical abstention thresholds only on a fixed match-disjoint calibration partition of the training data; validation remains development evidence rather than an independent calibration set.

### Evaluation and uncertainty

The primary paired contrast is candidate set versus 50/50 soft on severity-2 joint candidate NLL. Also report clean, severity-2, severity-4, Between, and overall supports where meaningful. Between predictions are evaluated descriptively and never used for training or model selection as a labelled third class.

**Clean safety metrics** are mandatory: joint balanced accuracy, macro F1, per-class recall including No Offence, confusion matrix, joint NLL, and calibration. Also report offence and conditional sanction metrics where valid, borderline-pair performance, risk-coverage curves, and per-view Jensen-Shannon disagreement with absent views masked. Do not let an overall or majority-class gain hide a clean-cohort regression.

Select loss weights, model hyperparameters, and checkpoints on validation only; fit calibration parameters and numerical thresholds on the held-out training calibration partition. Use at least **three training seeds** for final comparisons and report every seed. Compute paired **match-cluster bootstrap** intervals by resampling matches with all their actions; pre-register its seed and resample count. Freeze the complete protocol and comparison table, then evaluate **test once**.

### Exhaustive view-subset analysis

Using cached per-view embeddings, evaluate every non-empty subset (`2^V - 1`) for each action under the same masked pooling rule. Measure changes in joint probabilities, candidate NLL, correctness, confidence, and disagreement relative to single-view and all-view predictions. Stratify by view count, cohort, label, and match to identify necessary, redundant, or harmful evidence.

These subsets are correlated observations, not new independent training examples. Use match-cluster intervals and do not interpret observational view effects as causal camera recommendations.

### Current validation evidence and next decision

Four controlled twelve-run training studies have completed, with every method run under seeds 42/43/44 and no test evaluation. In `boundaryvar-study-20261208T212333925832Z`, candidate-set supervision achieved mean severity-2 joint candidate NLL **0.083544**, compared with **0.091175** for matched soft targets. The paired match-cluster 95% interval for candidate minus soft was **[-0.010393, -0.004692]** over 62 actions from 35 matches. This supports the narrow boundary-NLL hypothesis on validation, but clean No Offence recall was zero in every candidate and soft run; the clean safety requirement therefore failed.

Exhaustive analysis of all six candidate/soft checkpoints evaluated exactly 1,938 non-empty view-subset predictions per run. Full-view predictions matched the original runs, absent views remained masked, and all-view NLL was lower than mean single-view and leave-one-out NLL in every scored cohort and seed. Raw confidence and subset instability improved descriptive clean-cohort risk-coverage rankings, while offence Jensen-Shannon disagreement was weak. These are observational, uncalibrated results without match-cluster view-effect intervals, not causal camera conclusions.

The follow-up `boundaryvar-study-20261209T103734289887Z` changed only fit-only binary offence class weighting. Across methods, clean binary No Offence recall improved by **0.156863–0.176471**, but binary balanced-accuracy intervals crossed zero and severity-2 NLL regressed by **0.199134–0.232424**. Candidate out-of-set error increased from zero to **0.166667**. This variant is rejected rather than promoted.

The pre-registered `boundaryvar-study-20261210T173642525734Z` isolated weighting to the binary offence loss while leaving conditional sanction losses unweighted. Candidate No Offence recall reached **0.176471** and clean joint balanced accuracy/macro F1 improved slightly, but severity-2 NLL increased from **0.083544 to 0.310554** and out-of-set error from **0 to 0.161290**. The paired 95% match-cluster intervals for those regressions were **[0.177687, 0.282106]** and **[0.090476, 0.241935]**, respectively. The correction failed its explicit promotion gates and is rejected. Isolating the binary term therefore did not resolve the severity-safety trade-off; another weighting variant should not be promoted.

A separate six-checkpoint post-hoc operating-point study fitted clean-only thresholds on the reserved training-calibration partition and froze them before validation access. Candidate No Offence recall reached **0.480392** and binary balanced accuracy **0.608466**, with a paired 95% balanced-accuracy delta interval of **[0.052390, 0.160438]**. Clean joint metrics also improved, and raw probabilities/NLL reproduced exactly. However, severity-2 binary offence and gated-joint out-of-set errors both rose from **0 to 0.268817** (95% delta interval **[0.179478, 0.358984]**), failing the frozen safety gate. These errors are identical by construction under the coherent gate, not independent evidence. Thresholding is therefore rejected as the clean-safety correction and does not unlock test. Its selective-review curves remain descriptive, with no reviewer-performance or workload-saving claim.

The pre-registered `boundaryvar-study-20261211T182810083325Z` pooling study trained fresh max/mean arms for candidate/soft supervision under revision `5ccb239`, with matched initialization and batch ordering in every method/seed pair. Candidate mean pooling left binary and joint No Offence recall at **0** and binary balanced accuracy at **0.5**, reduced clean joint balanced accuracy from **0.298948 to 0.285082** and macro F1 from **0.278689 to 0.265379**, and failed nine of 16 candidate gate checks. Severity-2 NLL changed from **0.083544 to 0.082377**, but the delta interval **[-0.009304, 0.006681]** did not establish non-regression. Severity-2 decision errors remained zero in both arms. Mean pooling is therefore **rejected** as the clean-safety correction. Fresh max arms reproduced the historical max selected metrics to stored precision; this is computational reproducibility context, not independent scientific evidence.

All 45 selected-checkpoint and 45 final-epoch bootstrap contrasts have 10,000 valid resamples. Final-epoch sensitivity was hypothesis-generating only: candidate mean joint No Offence recall reached **0.078431**, but severity-2 NLL worsened from **0.082377** at selected checkpoints to **0.160806** at final checkpoints.

The resulting post-hoc-motivated selector screen froze its complete safety conjunction and **0.01** per-seed NLL feasibility allowance before replaying all 90 candidate/max epochs. A pre-replay source-schema amendment removed only the mathematically redundant severity-2 binary-error input and marked eight unavailable history fields as unmeasured; no substantive gate changed. Every seed had **zero eligible epochs**, so the screen returned **STOP** and closed this selector family without retraining, fallback, margin tuning, or prospective confirmation. The report is `artifacts/selector-feasibility/boundaryvar-selector-feasibility-20261211T204144544392Z/report.md`.

The controlled **BoundaryVAR-Adapt** study compared full VideoMAE backbone adaptation with a matched frozen backbone under candidate-set supervision. Its six-run protocol, training, resume, compute-gate, and reporting implementation were independently reviewed. The full-cohort T4 smoke passed all parity, gradient, masking, checkpoint, and compute audits in **0.897 hours**, with a **20.594-hour** total projection. Lightning subsequently stopped during adapted seed 43 and refused T4 restart because of insufficient balance. Only frozen/42, adapted/42, and frozen/43 completed; the study is therefore **`INCONCLUSIVE_COMPUTE`**, with all performance contrasts withheld. This is neither acceptance nor rejection of adaptation. Non-application inference and promoted-artifact foundations are implemented, but the production roadmap still blocks API/UI construction until Stage 0 is satisfied.

The CPU-only **BoundaryVAR-Ensemble Review** combined the three frozen candidate/max selected checkpoints with equal probability weights. Maximum-joint-confidence ranking reduced clean joint-error AURC from an equal individual mean of **0.364458** to **0.348411**; the ensemble-minus-mean delta was **-0.016047**, with a 10,000-resample paired match-cluster 95% interval of **[-0.024351, -0.007469]**. The pre-registered ranking hypothesis is supported and two complete runs produced byte-identical deterministic artifacts. However, binary and joint No Offence recall remained **0**, Red recall remained **0**, and severity-4 support was only **8**. This is selective-ranking evidence conditional on fixed checkpoints, not evidence of reviewer benefit, broad classification safety, calibration, promotion, or deployment readiness. Overall candidate NLL's ensemble-minus-mean gap (**-0.013143**) is reported only as a Jensen concavity gap.

Exact commands, supports, and report locations are recorded in `experiments/README.md`. The completed pooling report is `artifacts/lightning/pooling/comparison/report.md`; the contrast-free adaptation partial report is `artifacts/lightning/adaptation/comparison/report.md`; the independently verified ensemble report is `artifacts/ensemble-review/boundaryvar-ensemble-review-20261212T220712840488Z/report.md`. No test features or predictions have been produced, and no final-model or deployment claim is justified yet.

### EventMiner automatic data acquisition

The approved fully automatic EventMiner specification is in `docs/spark/2026-12-10-automated-referee-event-mining-design.md`. Its first metadata pilot gathered three pinned StatsBomb matches and exported 102 foul roots: 95 clean supervised observed decisions (83 No Card, 11 Yellow, 1 Red) and seven unresolved advantage cases excluded from supervision. Fourteen independent UUID-keyed source assertions and deterministic repeat exports passed.

These labels describe referee decisions **as recorded by StatsBomb**; they are not official reports, independent foul truth, or a source of general No Offence/Between labels. The raw data and derived artifacts remain local under their upstream terms. Video extraction is blocked until authorized matching footage is registered; no generic YouTube acquisition is used. Future EventMiner pretraining must be a separate controlled factor with canonical match-overlap checks against the locked MVFouls validation/test matches.

### Execution and deferred work

1. **Manifest audit:** verify protocol counts, match IDs, candidate sets, exclusion reasons, and view metadata before training.
2. **Cached features:** extract frozen VideoMAE-base embeddings once per view with masks; prototype the two heads and calibration on CPU.
3. **Pipeline pilot:** use one small GPU run to check masking, losses, selection, and artifact export; label it as a smoke check.
4. **Final comparison:** run the pre-registered primary methods and required baselines for at least three seeds, then perform the single frozen test evaluation.
5. **Artifacts:** retain portable configs, annotation/config hashes, manifests, checkpoints, calibration, predictions, bootstrap results, and concise tables. Do not duplicate preserved clips.

Ordinal severity losses, ordinal MAE/QWK objectives, and MatchVision/video-language explanation work are **deferred**. They are not part of the primary comparison and may be considered only after the candidate-set protocol is complete. Contact-focused sampling is likewise secondary to the frozen label-policy question.

The [production roadmap](production-roadmap.md) governs deployment. Calibrated joint probabilities, candidate-set uncertainty, view disagreement, and abstention can support human review, but they do not relax validation, multi-seed, or test-once requirements.

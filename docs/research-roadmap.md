# Research roadmap

## Recommendation: BoundaryVAR

**BoundaryVAR** is a label-policy and uncertainty study of multi-view foul decisions, not a claim of architectural novelty. Its contribution must come from controlled use of ambiguous severity annotations, calibrated four-way decisions, and view evidence. A systematic literature review remains necessary; no result or novelty claim is assured. Relevant crowded directions include [VARS](https://arxiv.org/html/2304.04617v1), [extended VARS](https://arxiv.org/html/2407.12483), and recent SoccerNet challenge systems.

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

### Execution and deferred work

1. **Manifest audit:** verify protocol counts, match IDs, candidate sets, exclusion reasons, and view metadata before training.
2. **Cached features:** extract frozen VideoMAE-base embeddings once per view with masks; prototype the two heads and calibration on CPU.
3. **Pipeline pilot:** use one small GPU run to check masking, losses, selection, and artifact export; label it as a smoke check.
4. **Final comparison:** run the pre-registered primary methods and required baselines for at least three seeds, then perform the single frozen test evaluation.
5. **Artifacts:** retain portable configs, annotation/config hashes, manifests, checkpoints, calibration, predictions, bootstrap results, and concise tables. Do not duplicate preserved clips.

Ordinal severity losses, ordinal MAE/QWK objectives, and MatchVision/video-language explanation work are **deferred**. They are not part of the primary comparison and may be considered only after the candidate-set protocol is complete. Contact-focused sampling is likewise secondary to the frozen label-policy question.

The [production roadmap](production-roadmap.md) governs deployment. Calibrated joint probabilities, candidate-set uncertainty, view disagreement, and abstention can support human review, but they do not relax validation, multi-seed, or test-once requirements.

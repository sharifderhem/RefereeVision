# Research roadmap

This document owns BoundaryVAR methodology, future comparisons, and deferred research. Current evidence and numerical outcomes are recorded in [research evidence](research/evidence.md); prior art and publication claims are governed by [BoundaryVAR positioning](research/boundaryvar-review/positioning.md).

## BoundaryVAR scope

**BoundaryVAR** is a label-policy and uncertainty study of multi-view foul decisions, not a claim of architectural novelty. Its protocol combines annotation-derived candidate sets, coherent offence/conditional-sanction decisions, clean/grey safety evaluation, and exhaustive view analysis. Candidate-mass NLL is an established partial-label objective; any novelty claim must follow the literature boundaries in the positioning document.

## Frozen manifests and supervision

Build manifests before training and keep every view of an action together. Report action, match, and view counts for `clean`, `severity_2`, `severity_4`, and `between`, plus every exclusion. Use the [canonical usable-data totals](research/evidence.md#usable-mvfouls-data) for manifest audits. Test manifests may be constructed for later locked evaluation, but building them is not model evaluation.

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

## Primary question and matched baselines

**Primary hypothesis:** on identical clean + severity-2 + severity-4 training actions, candidate-set supervision improves severity-2 joint candidate NLL over 50/50 soft targets without degrading clean safety metrics. Severity-2 joint candidate NLL is the primary validation endpoint; severity-4 and other grey results are secondary.

“Clean safety” here denotes the frozen clean-class metrics and non-regression gates used for model comparison. It does not itself establish deployment safety, calibration, or reviewer benefit. See the canonical [terminology contract](research/evidence.md#terminology-facts-decisions-and-interpretations) for the distinction between hypotheses, observed facts, frozen decisions, and interpretations.

Keep backbone, frames, augmentation, optimization budget, manifests, view masks, and validation selection fixed across methods:

1. **Candidate set:** the joint candidate-set NLL above.
2. **50/50 soft:** severity 2 splits joint target mass equally across No Card/Yellow; severity 4 splits it equally across Yellow/Red.
3. **Hard boundary:** use one frozen lower-severity mapping: severity 2 → No Card and severity 4 → Yellow.
4. **Clean-only:** exclude severity 2/4 and Between from training. Compare it on the shared clean cohort, not as an equally trained combined-cohort method.

Do not add an explicit five-state classifier or tune boundary mappings after viewing results. Fit temperatures and numerical abstention thresholds only on a fixed match-disjoint calibration partition of the training data; validation remains development evidence rather than an independent calibration set.

## Evaluation and uncertainty

The primary paired contrast is candidate set versus 50/50 soft on severity-2 joint candidate NLL. Also report clean, severity-2, severity-4, Between, and overall supports where meaningful. Between predictions are evaluated descriptively and never used for training or model selection as a labelled third class.

**Clean safety metrics** are mandatory: joint balanced accuracy, macro F1, per-class recall including No Offence, confusion matrix, joint NLL, and calibration. Also report offence and conditional sanction metrics where valid, borderline-pair performance, risk-coverage curves, and per-view Jensen-Shannon disagreement with absent views masked. Do not let an overall or majority-class gain hide a clean-cohort regression.

Select loss weights, model hyperparameters, and checkpoints on validation only; fit calibration parameters and numerical thresholds on the held-out training calibration partition. Use at least **three training seeds** for final comparisons and report every seed. Compute paired **match-cluster bootstrap** intervals by resampling matches with all their actions; pre-register its seed and resample count. Freeze the complete protocol and comparison table, then evaluate **test once**.

## Exhaustive view-subset analysis

Using cached per-view embeddings, evaluate every non-empty subset (`2^V - 1`) for each action under the same masked pooling rule. Measure changes in joint probabilities, candidate NLL, correctness, confidence, and disagreement relative to single-view and all-view predictions. Stratify by view count, cohort, label, and match to identify necessary, redundant, or harmful evidence.

These subsets are correlated observations, not new independent training examples. Use match-cluster intervals and do not interpret observational view effects as causal camera recommendations.

## Frozen-feature comparison status and optional future work

The essential frozen-feature model comparison table is complete with the [direct joint class-weighting study](research/evidence.md#boundaryvar-direct-joint-class-weighting). The [minimal learned-view-aggregation comparison](research/evidence.md#boundaryvar-view-attention-study), [direct four-way hard-label cross-entropy comparison](research/evidence.md#boundaryvar-direct-joint-study), and [fixed-checkpoint selective-ranking comparisons](research/evidence.md#boundaryvar-selective-ranking-review) are also completed evidence.

**Optional later priority:** domain-pretrained frozen features. Consider MatchVision only after canonical match-overlap checks and verification that its downstream foul setup is reproducible. This is a separate optional direction and was not required for the final evaluation protocol.

Completing the frozen-feature table was followed by exactly one [sealed test evaluation](research/evidence.md#sealed-locked-test-evaluation), with both co-primary hypotheses accepted independently. No further test tuning, rerun, or test-driven development is permitted. Any optional future intervention requires its own registered hypothesis, controlled development protocol, and compute feasibility review; it cannot reuse the sealed test for tuning or selection.

## Next constraints

1. **Complete fresh adaptation:** a complete fresh adaptation study remains compute-blocked. It requires sufficient compute under a frozen execution protocol; the existing partial attempt provides no adaptation performance contrast. See [adaptation evidence](research/evidence.md#full-backbone-adaptation).
2. **All-open storage and rights:** make a deliberate storage, rights, and scope decision before any approximately 12 GB event retrieval. The completed [pinned inventory](research/evidence.md#eventminer-all-open-pinned-inventory) does not authorize or launch a full download.

## EventMiner future research controls

EventMiner is a secondary automatic data-acquisition, provenance, and governance component. Its observed-decision label and rights contracts are defined in the [dated specification](spark/2026-12-10-automated-referee-event-mining-design.md); current pilot evidence is in [research evidence](research/evidence.md#eventminer-metadata-pilot).

Future EventMiner pretraining must be a separate controlled factor with the same architecture, optimization budget, downstream cohort, seeds, calibration, and selection rule with and without pretraining. Perform canonical match-overlap checks and exclude any external match overlapping locked MVFouls validation or test. Event-derived labels are not automatically comparable to MVFouls human annotations.

## New-study execution checklist

Apply this sequence to each future registered study; it is not a list of incomplete milestones from the initial BoundaryVAR work:

1. **Manifest audit:** verify usable-data totals, match IDs, candidate sets, exclusion reasons, and view metadata before training.
2. **Reusable inputs:** cache frozen per-view embeddings with masks where applicable, and keep all compared methods on identical action IDs.
3. **Pipeline smoke:** use a small labelled run to check masking, losses, selection, and artifact export; keep it separate from scientific evidence.
4. **Controlled comparison:** execute the pre-registered methods and seed plan without changing cohorts or selection rules after seeing outcomes.
5. **Sealed-test boundary:** the project's single sealed evaluation is complete. Do not reuse it for future development; any distinct future research requires a separately justified evaluation protocol.
6. **Artifacts:** retain portable configs, annotation/config hashes, manifests, checkpoints, calibration, predictions, bootstrap results, and concise tables. Do not duplicate preserved clips.

## Deferred work

Ordinal severity losses, ordinal MAE/QWK objectives, and MatchVision/video-language explanation work are deferred and are not part of the primary candidate-set comparison. Contact-focused sampling is secondary to the frozen label-policy question.

The [production roadmap](production-roadmap.md) governs deployment. Calibrated joint probabilities, candidate-set uncertainty, view disagreement, and abstention may support future human review, but they do not relax validation, multi-seed, or test-once requirements.

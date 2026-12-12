# BoundaryVAR research positioning

## Decision

The strongest defensible primary contribution is a **controlled label-policy and safety study of naturally borderline football-referee annotations**. BoundaryVAR applies established marginal-likelihood partial-label supervision to annotation-derived adjacent-sanction sets inside a coherent offence/conditional-sanction model, then evaluates clean classes and boundary cohorts with matched multi-seed comparisons and explicit negative results.

The candidate-set loss itself is **not novel**. Its exhaustive, label-policy-aware multi-view subset analysis is a potentially useful secondary empirical contribution. EventMiner is a secondary data-acquisition, provenance, and governance component, not a source of independent foul truth.

This conclusion follows a structured review of 33 unique primary records, not an exhaustive systematic review or a legal opinion.

## Mathematical position

For candidate set \(C\) and joint probabilities \(p\), BoundaryVAR uses

\[
L_{\mathrm{candidate}}=-\log\sum_{j\in C}p_j.
\]

This is the marginal-likelihood objective of Jin and Ghahramani (`jin2002learning`) and is equivalent to Feng et al.'s classifier-consistent estimator up to an additive constant (`feng2020provably`). Lv et al. analyze the same maximum-likelihood loss directly (`lv2024whatmakes`). Imprecise Label Learning maximizes the same marginalized likelihood in its PLL case; its normalized-posterior EM update is gradient-equivalent in the same-input case, while augmentation and alternating optimization distinguish the implemented recipe (`chen2024imprecise`). BoundaryVAR therefore must cite and name this identity rather than presenting the loss as a new algorithm.

For offence probability \(o\) and conditional sanction probabilities \(r_s\),

\[
p_0=1-o,\qquad p_{1+s}=o r_s.
\]

Because every severity-2/4 candidate is an offence, candidate NLL factorizes exactly into binary offence NLL plus conditional sanction candidate-mass NLL. This chain-rule factorization is useful coherence engineering, not a new learning principle. Uniform 50/50 targets are a different established average-candidate objective; hard boundaries select one candidate. Adjacent severity intervals also have ordinal-label precedent, but BoundaryVAR has no ordinal-distance or rank-consistency contribution.

## Claim matrix

| Proposed contribution | Classification | Evidence-based boundary |
|---|---|---|
| Four-way offence/severity classification from multiple views | Established | Original VARS and official SoccerNet challenges (`held2023vars`; `cioppa2024soccernetchallenges`). |
| Max/mean, attention, live/replay, or query-based view aggregation | Established | VARS, extended VARS, 2025 challenge winner, and STQNet (`held2025towardsvars`; `giancola2025soccernetchallenges`; `pu2026stqnet`). |
| Candidate-set mass NLL | Established | Direct partial-label and maximum-likelihood precedent (`jin2002learning`; `feng2020provably`; `lv2024whatmakes`). |
| Coherent offence × conditional sanction probabilities | Domain application | Standard probability factorization supporting coherent candidate mass. |
| Applying established candidate-mass supervision to MVFouls severity 2/4 in a matched label-policy study | Potentially novel as an integrated study configuration | No included MVFouls classifier used this objective; original VARS excluded these annotations. Avoid unqualified “first” wording. |
| Clean/grey safety gates, candidate NLL, out-of-set error, multi-seed paired match-cluster intervals, and reported failed corrections | Potentially novel as an evaluation package | The included direct records focus mainly on hard-label accuracy/BA and do not report this complete package. |
| Exhaustive per-action \(2^V-1\) masked view subsets with joint probabilities, candidate NLL, and per-view JS disagreement | Potentially novel as an exact secondary analysis | Original VARS evaluates selected combinations. No exact match was verified in the accessible VLM-instability material; full-text comparison remains pending (`noworolnik2026referee`). |
| Temperature scaling, confidence thresholds, seed ensembles, or disagreement-based review | Established | General selective prediction and FoulMFNet already cover these ideas (`guo2017calibration`; `geifman2017selective`; `xue2026foulmfnet`). |
| Automatic StatsBomb observed-decision extraction with explicit exclusions, provenance, and rights gates | Domain application / systems contribution | Supported by official schema and terms; not independent truth or MVFouls-equivalent labels (`statsbomb2019events`; `statsbomb2023agreement`). |
| New partial-label loss, ordinal objective, calibration method, or human-review method | Unsupported | Contradicted by the included methodological records. |
| State-of-the-art foul recognition or human-level refereeing | Unsupported | Stronger external systems exist under differing protocols; current clean-safety gates fail. |
| Improved reviewer accuracy, reduced workload, trustworthy uncertainty, or causal camera recommendations | Unsupported | No BoundaryVAR assisted-human study or causal view intervention exists. |
| Any full-backbone adaptation effect | Unsupported | The six-run attempt is `INCONCLUSIVE_COMPUTE`; all partial performance contrasts are withheld. |

## Empirical claim boundary

For the primary candidate-versus-soft supervision comparison, current evidence supports only the narrow validation finding that candidate-set supervision improved severity-2 joint candidate NLL over matched 50/50 soft targets. Every candidate/soft run had zero clean No Offence recall. Whole-joint and offence-component weighting, post-hoc thresholds, mean pooling, and the checkpoint-selector family failed their frozen requirements or were closed. These negative results are part of the contribution only when reported with their exact protocols and limitations.

No test features, predictions, or evaluation have been produced. No model is promoted. No real-time, full-match, autonomous-referee, production-readiness, or deployment-safety claim follows.

## Missing comparisons, in priority order

1. **Direct four-way hard-label cross-entropy under the same frozen features and cohort.** Needed to isolate coherent two-head factorization from candidate-set supervision.
2. **Matched learned view aggregation.** Extended-VARS-style attention is the strongest architectural comparator to controlled max/mean pooling.
3. **Direct joint class weighting.** Existing offence-only weighting does not answer how a conventional weighted four-way classifier handles the same cohorts.
4. **Domain-pretrained frozen features.** MatchVision is relevant only after canonical match-overlap checks and verification that its downstream foul setup is reproducible.
5. **Selective-review baselines.** Compare calibrated maximum probability, seed-ensemble disagreement, per-view disagreement, and subset instability on identical cohorts before claiming a useful review signal.

These are positioning requirements, not permission to run unregistered sweeps. Each future intervention requires its own controlled protocol and compute feasibility review.

## EventMiner paper role

Place EventMiner in methods/appendix material on automatic data acquisition and governance. Describe its three-match pilot as pipeline validation over provider-recorded referee decisions: 102 roots, 95 supervised observed decisions, and seven unresolved advantage cases. Do not describe those labels as independent truth, general No Offence/Between supervision, or MVFouls-equivalent borderline severity.

StatsBomb metadata access grants no matching-video rights. Derived annotations remain local unless redistribution is permitted. Any future EventMiner pretraining/domain-transfer experiment must be a separate controlled factor with canonical match-overlap checks. It should not become a second primary contribution in the current paper.

## Completed CPU-only ensemble analysis

**Name:** BoundaryVAR-Ensemble Review. **Status:** completed and independently verified; validation-only, no promotion or test unlock.

Use only the three completed fresh candidate/max selected checkpoints from the pooling study, seeds 42/43/44, and their existing validation predictions. The single changed factor is probability aggregation across training seeds; no retraining, threshold tuning, test access, or incomplete adaptation output is permitted.

- **Hypothesis:** ranking clean actions by the ensemble's maximum joint confidence lowers clean joint-error area under the risk-coverage curve relative to the equal mean of the three individual-run AURCs.
- **Primary endpoint:** ensemble-minus-individual-mean clean AURC over the 325 clean validation actions. For each run or ensemble, include complete confidence-tie groups, evaluate joint 0/1 error after every distinct descending threshold, and integrate risk against empirical coverage using the trapezoidal rule with a `(coverage=0, risk=0)` origin. Lower is better.
- **Uncertainty:** 10,000 paired validation match-cluster percentile resamples, seed `20261215`; resample all actions within a match, recompute each AURC and the paired delta, and report the 95% interval.
- **Mandatory safety outcomes:** clean binary/joint balanced accuracy, macro F1, No Offence and offence recalls, severity-2/4 candidate NLL and out-of-set error, with supports.
- **Descriptive probability analysis:** report ensemble and individual-mean overall supervised candidate NLL over all 395 clean + severity-2 + severity-4 actions. Their nonpositive ensemble-minus-mean gap is guaranteed by Jensen's inequality and is therefore a descriptive Jensen gap, not a hypothesis test or evidence of a discovered improvement.
- **Secondary review analysis:** separate severity-2/4 candidate-out-of-set risk-coverage curves for ensemble and individual runs, with no reviewer-benefit claim.
- **Decision boundary:** validation-only methodological evidence; no promotion, calibration, or test unlock. Any fitted temperature or numerical operating threshold is outside this analysis.

The complete frozen configuration is `configs/experiments/boundaryvar-ensemble-review.yaml`. Independent reviewers approved the protocol, the passed pre-outcome alignment/reproduction audit, the implementation, and the final numerical/decision audit. Recorded pre-outcome amendments corrected only the cache action-ID schema (0 through 410 excluding 221) and audit-only cross-runtime replay tolerances; saved hash-pinned predictions remained the sole scientific probability source.

**Verified outcome:** clean joint-error AURC was **0.34841088550398513** for the ensemble versus an equal individual mean of **0.364458209337938**. The ensemble-minus-mean delta was **-0.016047323833952853**, with a 10,000-resample paired match-cluster 95% interval of **[-0.02435121521396623, -0.007468822881307864]**. The pre-registered hypothesis is therefore supported. Two complete runs produced byte-identical deterministic scientific artifacts.

This result is conditional on the three fixed checkpoints and describes validation match sampling only. Binary and joint No Offence recall and Red recall all remained **0**; clean binary balanced accuracy remained **0.5**. Severity-2 candidate NLL was **0.083340581903209** with zero out-of-set error over 62 actions, while severity-4 out-of-set error was **0.5** over only 8 actions. Overall supervised candidate NLL was **0.8186015962395482** versus individual mean **0.8317450829977086**; the **-0.01314348675816035** gap is descriptive Jensen concavity, not an independent improvement test. No reviewer-benefit, workload, calibration, promotion, test, or deployment claim follows. The primary report is `artifacts/ensemble-review/boundaryvar-ensemble-review-20261212T220712840488Z/report.md`.

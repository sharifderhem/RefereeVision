# BoundaryVAR research positioning

This document owns literature positioning, novelty limits, and claim wording. Study protocols and future comparisons belong to `docs/research-roadmap.md`; exact results and current research status belong to `docs/research/evidence.md`.

## Decision

The strongest defensible primary contribution is a **controlled label-policy and safety study of naturally borderline football-referee annotations**. BoundaryVAR applies established marginal-likelihood partial-label supervision to annotation-derived adjacent-sanction sets inside a coherent offence/conditional-sanction model, then evaluates clean classes and boundary cohorts with matched multi-seed comparisons and explicit negative results.

The candidate-set loss itself is **not novel**. Its exhaustive, label-policy-aware multi-view subset analysis is a potentially useful secondary empirical contribution. EventMiner is a secondary data-acquisition, provenance, and governance component, not a source of independent foul truth.

This conclusion follows a structured review of **33 unique primary records**, not an exhaustive systematic review or a legal opinion. A systematic literature review remains necessary for any future exhaustive or publication-grade priority claim.

## Mathematical and methodological position

BoundaryVAR uses the candidate-mass NLL defined in the [research roadmap](../../research-roadmap.md#frozen-manifests-and-supervision). This is the marginal-likelihood objective of Jin and Ghahramani (`jin2002learning`) and is equivalent to Feng et al.'s classifier-consistent estimator up to an additive constant (`feng2020provably`). Lv et al. analyze the same maximum-likelihood loss directly (`lv2024whatmakes`). Imprecise Label Learning maximizes the same marginalized likelihood in its PLL case; its normalized-posterior EM update is gradient-equivalent in the same-input case, while augmentation and alternating optimization distinguish the implemented recipe (`chen2024imprecise`). BoundaryVAR must cite and name this identity rather than presenting the loss as a new algorithm.

The offence × conditional-sanction joint probabilities are standard chain-rule factorization. This supports coherent candidate mass and exact factorization of offence-only candidate NLL into binary offence and conditional sanction terms; it is useful coherence engineering, not a new learning principle. Uniform 50/50 targets are a different established average-candidate objective, and hard boundaries select one candidate. Adjacent severity intervals also have ordinal-label precedent, but BoundaryVAR has no ordinal-distance or rank-consistency contribution.

## Claim matrix

| Proposed contribution | Classification | Evidence-based boundary |
|---|---|---|
| Four-way offence/severity classification from multiple views | Established | Original VARS and official SoccerNet challenges (`held2023vars`; `cioppa2024soccernetchallenges`). |
| Max/mean, attention, live/replay, or query-based view aggregation | Established | VARS, extended VARS, 2025 challenge winner, and STQNet (`held2025towardsvars`; `giancola2025soccernetchallenges`; `pu2026stqnet`). |
| Candidate-set mass NLL | Established | Direct partial-label and maximum-likelihood precedent (`jin2002learning`; `feng2020provably`; `lv2024whatmakes`). |
| Coherent offence × conditional sanction probabilities | Domain application | Standard probability factorization supporting coherent candidate mass. |
| Applying established candidate-mass supervision to MVFouls severity 2/4 in a matched label-policy study | Potentially novel as an integrated study configuration | No included MVFouls classifier used this objective; original VARS excluded these annotations. Avoid unqualified “first” wording. |
| Clean/grey safety gates, candidate NLL, out-of-set error, multi-seed paired match-cluster intervals, and reported failed corrections | Potentially novel as an evaluation package | The included direct records focus mainly on hard-label accuracy/BA and do not report this complete package. |
| Exhaustive per-action `2^V-1` masked view subsets with joint probabilities, candidate NLL, and per-view JS disagreement | Potentially novel as an exact secondary analysis | Original VARS evaluates selected combinations. No exact match was verified in the accessible VLM-instability material; full-text comparison remains pending (`noworolnik2026referee`). |
| Temperature scaling, confidence thresholds, seed ensembles, or disagreement-based review | Established | General selective prediction and FoulMFNet already cover these ideas (`guo2017calibration`; `geifman2017selective`; `xue2026foulmfnet`). |
| Automatic StatsBomb observed-decision extraction with explicit exclusions, provenance, and rights gates | Domain application / systems contribution | Supported by official schema and terms; not independent truth or MVFouls-equivalent labels (`statsbomb2019events`; `statsbomb2023agreement`). |
| New partial-label loss, ordinal objective, calibration method, or human-review method | Unsupported | Contradicted by the included methodological records. |
| State-of-the-art foul recognition or human-level refereeing | Unsupported | Stronger external systems exist under differing protocols; current clean-safety requirements have not produced a promotable model. |
| Improved reviewer accuracy, reduced workload, trustworthy uncertainty, or causal camera recommendations | Unsupported | No BoundaryVAR assisted-human study or causal view intervention exists. |
| Any full-backbone adaptation effect | Unsupported | The study is compute-inconclusive; see the canonical evidence for its execution boundary. |

## Empirical claim boundary

Development evidence supports the narrow candidate-set severity-2 NLL finding and the fixed-checkpoint ensemble selective-ranking finding. In exactly one [sealed test evaluation](../evidence.md#sealed-locked-test-evaluation), both frozen directional rules returned **ACCEPT** independently: one for candidate-ensemble severity-2 NLL and one for ensemble AURC relative to the individual mean. These are narrow statistical decisions, not model promotion or a composite winner. Observed recalls were **0/22 No Offence** and **0/5 Red**, so the deployment judgment remains absolute clean-safety inadequacy. See the [terminology contract](../evidence.md#terminology-facts-decisions-and-interpretations).

Weighting, operating-point, pooling, selector, direct-joint, view-attention, and direct-joint-weighting outcomes must be described with their exact protocols and negative decisions from [research evidence](../evidence.md). The adaptation attempt remains compute-inconclusive rather than accepted or rejected.

No model is promoted, and no reviewer-benefit, workload-saving, calibration, real-time, full-match, autonomous-referee, production-readiness, or deployment-safety claim follows. No further test tuning, rerun, or test-driven development is permitted. Optional future work is owned by the [research roadmap](../../research-roadmap.md#frozen-feature-comparison-status-and-optional-future-work).

## EventMiner paper role

Place EventMiner in methods/appendix material on automatic data acquisition and governance. Describe its three-match pilot as pipeline validation over provider-recorded referee decisions, using the exact counts and limitations in [research evidence](../evidence.md#eventminer-metadata-pilot). Do not describe those labels as independent truth, general No Offence/Between supervision, or MVFouls-equivalent borderline severity.

StatsBomb metadata access grants no matching-video rights. Derived annotations remain local unless redistribution is permitted. Any future EventMiner pretraining/domain-transfer experiment must be a separate controlled factor with canonical match-overlap checks. It should not become a second primary contribution in the current paper.

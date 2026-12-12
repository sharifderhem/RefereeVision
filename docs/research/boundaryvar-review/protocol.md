# BoundaryVAR novelty and claim-boundary review protocol

## Purpose

Determine which BoundaryVAR contributions are established, domain applications, potentially novel, or unsupported before framing the research paper. This is a structured, reproducible related-work review, not a claim of exhaustive systematic-review coverage.

Search cutoff: **2026-12-12**. Searches and screening occur without accessing MVFouls test features, labels, predictions, or evaluation.

## Research questions

1. How do MVFouls, VARS, SoccerNet challenge systems, and subsequent architectures handle multiple views, offence/sanction labels, ambiguous severity, calibration, abstention, and human review?
2. Is BoundaryVAR's candidate-set mass loss mathematically an instance of an existing partial-label, imprecise-label, superset, or complementary-label objective?
3. Which ordinal-severity, calibrated-decision, selective-prediction, and human-in-the-loop contributions are already established in refereeing or closely related video decision systems?
4. What multi-view subset, view-disagreement, and automated event-metadata analyses have already been reported?
5. What is the strongest defensible BoundaryVAR contribution, which comparisons are missing, and which claims must remain unsupported?

## Sources and search strategy

Search the public web for discovery, then verify bibliographic and technical claims against primary records on arXiv, CVF Open Access, official SoccerNet challenge reports, publisher pages, and authors' official repositories. Use backward and forward citation chasing where public indexes expose it. Record every executed query, source, search date, and screening count; do not invent database coverage or citation counts.

Workstream queries include synonyms and combinations derived from:

- **Referee systems:** `SoccerNet MVFouls VARS`, `SoccerNet 2024 2025 video assistant referee challenge`, `multi-view foul classification severity referee subjectivity`, `video assistant referee calibrated uncertainty human review`.
- **Ambiguous labels:** `partial label learning candidate set loss`, `imprecise label learning candidate sets`, `superset learning cross entropy candidate mass`, `ambiguous ordinal labels severity video classification`.
- **Calibration and review:** `selective prediction video classification calibration abstention`, `human in the loop sports referee AI uncertainty`, `ordinal severity calibration video`, `multi-view disagreement selective prediction`.
- **Views and acquisition:** `multi-view subset analysis video classification`, `camera view disagreement foul recognition`, `SoccerNet event metadata automatic annotation referee decisions`, `StatsBomb foul referee decision dataset video`.

## Eligibility

Include primary papers, preprints, official challenge reports, or official datasets/software documentation when they directly address a research question or provide a necessary comparison. Include recent influential methods and the strongest directly comparable systems, not only positive results. General machine-learning papers are included when their objective or evaluation can be mapped precisely to BoundaryVAR.

Exclude secondary summaries when a primary source is available, non-football domain applications without a transferable methodological distinction, unverifiable claims, and records lacking a stable public URL. Do not treat repository claims as peer-reviewed evidence.

## Evidence extraction

For every included record, collect: stable identifier and URL; version/year; peer-review/report status; dataset, split, and overlap; exact label semantics; offence and sanction treatment; ambiguity/objective; view aggregation; calibration and abstention; evaluation protocol and metrics; human comparison or review; code availability; relevant quantitative or conceptual claim; limitations; and overlap with BoundaryVAR.

Classify proposed BoundaryVAR claims as **established**, **domain application**, **potentially novel**, or **unsupported**. Mathematical equivalence must be shown explicitly rather than inferred from similar terminology. Missing evidence is recorded as `not reported`, not converted into a negative result.

## Synthesis and completion gate

The final positioning must identify the strongest defensible primary contribution, secondary analyses, explicit non-claims, missing baselines or conceptual distinctions, and EventMiner's appropriate paper role. It must prioritize one CPU-only follow-up analysis using existing completed validation evidence, with its hypothesis and reporting status frozen before execution. Incomplete adaptation runs are excluded from all empirical claims.

The review is complete when `evidence.csv`, `references.bib`, and `positioning.md` are internally consistent, every included record has a verified primary URL, executed searches and screening counts are reported, and an independent reviewer checks the claim matrix against the cited evidence.

# Automated Referee Event Mining Design

> **Dated specification: 2026-12-10.** This document preserves the approved three-match EventMiner label, rights, synchronization, schema, and acceptance contracts. Future tense describes the design at approval time. For subsequent implementation evidence, see the [original pilot](../research/evidence.md#eventminer-metadata-pilot) and [World Cup scale-up](../research/evidence.md#eventminer-world-cup-2022-scale-up); for current run instructions, see the [experiment registry](../../experiments/README.md#eventminer-metadata-pilot).

## Objective

Build a fully automatic RefereeVision pipeline that converts structured match events and authorized match footage into versioned incident clips and observed-referee-decision manifests. No manual annotation or manual timestamp synchronization is part of the workflow.

The component is named **RefereeVision EventMiner**. It is a data-acquisition and evaluation input pipeline, not an independent source of objective foul truth.

## Label contract

The primary target is **the referee decision as recorded by StatsBomb**, not the referee's official report and not an independent assessment of whether that decision was correct. StatsBomb is a third-party event provider; completeness, official-report provenance, and correctness are not assumed. Every supervised exported record must use `label_kind=statsbomb_observed_referee_decision` and retain the upstream event evidence. Unlabelled candidate exports must use a distinct candidate status and cannot enter supervised training.

For StatsBomb `Foul Committed` events:

- A foul with no attached card maps to observed `Offence - No Card`.
- An attached `Yellow Card` maps to observed `Offence - Yellow`.
- An attached `Red Card` or `Second Yellow Card` maps to observed `Offence - Red`; the raw card value is preserved.
- `penalty`, `advantage`, `offensive`, foul type, location, players, and teams remain contextual attributes rather than additional target classes.
- `Bad Behaviour` cards are excluded from the foul cohort because they are not necessarily sanctions for fouls.
- One canonical incident is created per `Foul Committed` root. Only a directly linked, type-checked `Foul Won` is consolidated as evidence; arbitrary transitive related-event merging is forbidden. No linked `Foul Won` UUID is a valid complete case and remains eligible for supervision.
- StatsBomb can record a called-back advantage as a second, unlinked foul. For this milestone, every root with `foul_committed.advantage=true` is marked `unresolved` with reason `advantage_callback_unverifiable` and excluded from clean supervised exports. This deliberately conservative policy neither merges possible duplicates nor treats them as confirmed independent incidents.
- A direct UUID reference whose target is absent, has the wrong type, or is inconsistent produces an `unresolved` record. Multiple valid direct counterparts or contradictory consolidated evidence also produce `unresolved` records with explicit reasons. An unpaired `Foul Won` is not a foul root and never creates a supervised incident. Only the root foul payload determines the observed sanction; generic related events and `Bad Behaviour` never contribute a card.

For compatibility with the existing BoundaryVAR label map, observed No Card/Yellow/Red outcomes may additionally map to clean severity values 1/3/5. This is an explicit decision-outcome mapping, not a claim that StatsBomb contains MVFouls severity annotations.

StatsBomb does not supply general No Offence, Between, severity-2, or severity-4 judgments. These labels remain unknown and their incidents are excluded from supervised clean-label exports. Absence of a foul event never becomes a No Offence label. Another source may supply No Offence only through an explicit no-foul decision field. Uncalled contacts may be exported separately as unlabelled candidates, never as negative training examples.

VAR status is `unknown` unless an upstream source explicitly records it. A final card or penalty does not establish whether VAR reviewed or changed a decision.

## Source and rights policy

StatsBomb Open Data is the first structured event adapter. Input files are pinned by repository commit and match ID. StatsBomb attribution and its Public Data User Agreement apply. Event JSON, enriched event dumps, or derived annotations are not redistributed unless the applicable terms or written permission allow it. The public repository can always contain the adapter, schema, validation code, and instructions for users to obtain the upstream data themselves.

Match video is accepted only through an asset registry recording the rightsholder, license or authorization, permitted uses, redistribution status, attribution, expected file hash, and source version. Public viewing availability is not treated as download or redistribution permission.

There is no generic YouTube downloader. YouTube or other remote references may be stored as exploratory references, but they are excluded from frozen public benchmark exports. Only media explicitly approved for redistribution can be published as downloadable clips.

SoccerTrack v2 is excluded from this observed-referee-decision pilot because its existing event labels do not provide the necessary offence and sanction decisions. It may support a separate future contact-mining project with a different label contract.

If no authorized matching footage is available, EventMiner must still complete its metadata-only deliverable and report video extraction as blocked. It must not bypass source restrictions.

## Architecture and data flow

```text
Pinned event data + registered media assets
                  ↓
       Source-specific event adapters
                  ↓
 Observed-decision incident candidate records
                  ↓
 Automatic match identity and match-clock synchronization
                  ↓
 Confidence gate and clip-boundary calculation
                  ↓
 Frame-accurate clip extraction and media verification
                  ↓
 Schema, rights, provenance, and split validation
                  ↓
 Versioned manifests + permitted media/clips
             ↙                         ↘
 Controlled research inputs       Shared inference/reviewer inputs
```

Reusable logic belongs in `src/football_referee/`; the metadata milestone uses a thin `experiments/mine_incidents.py` entry point. The existing `football-referee` CLI is unchanged because its current model/training configuration is not required by a StatsBomb-only command. The implementation should remain divided into source adapters, incident schema, synchronization, extraction, and export validation rather than one large script.

New data is stored outside `original_studio/`. Existing SoccerNet clips and annotations remain read-only and are never copied into a public export. `AGENTS.md` defines the preserved SoccerNet dataset boundary and the EventMiner storage and rights rules.

## Incident and media schema

Each media asset records:

- Stable asset and source-scoped match identifiers
- Local relative path or remote reference
- Expected SHA-256, duration, frame rate, and resolution when available
- Rightsholder, license/authorization, attribution, and redistribution permission
- Source version, retrieval timestamp, availability status, and removal tombstone
- Reproducibility tier: redistributable media, authorized user-supplied local media, or exploratory remote reference

Each incident records:

- Stable incident ID, match ID, upstream source, source commit, root event UUID, event index, and every consolidated evidence UUID
- Machine-readable `record_status`: `supervised`, `candidate`, `unresolved`, or `excluded`, plus an ordered `exclusion_reasons` array
- Raw integer `period` validated against the source event, raw period-relative timestamp string, integer `period_time_ms`, raw match-clock minute/second, and configured pre/post-roll
- Per-asset synchronized raw-media timestamps and synchronization confidence/evidence when media processing is enabled
- Teams, players, location, possession, play pattern, related event UUIDs, and foul context where available
- The raw optional `foul_committed` payload or explicit null, a `foul_payload_present` boolean, a separate `card_present` boolean, exact observed sanction text or explicit No Card, coarser joint class, label kind, mapping version, and supervision eligibility. An absent optional payload on a `Foul Committed` root is valid and means no additional foul attributes; it is not an invalid record or an inferred No Offence label.
- Null offence/severity fields for unsupported No Offence, Between, severity-2, and severity-4 targets; VAR status remains `unknown`
- View IDs and per-view timing where multiple authorized views exist
- Manifest schema version, input hashes, dirty-worktree status, package and code revisions, and exporter version

`period_time_ms` is parsed from the raw `timestamp` and is the only event anchor. Minute/second remain contextual match-clock fields and never replace subsecond timing. No fixed 45/90/105-minute global video offset is constructed. Period 5 is excluded from the foul cohort; periods 3–4 remain explicitly identified as extra time.

Clean-supervised validation fails if an unsupported target is populated, a candidate or unresolved record is marked supervised, card presence conflicts with the normalized sanction, the root event evidence is missing, or a present raw payload is not preserved exactly. Observed decisions remain separate from any future independent annotation. A model prediction is never written into the observed-decision or ground-truth fields.

## Automatic synchronization

StatsBomb `timestamp` is period-relative; `minute` and `second` represent the match clock. Neither is treated directly as a broadcast video offset. Extra time, injury time, halftime, pre-roll, edits, and shootout periods must remain distinguishable.

The synchronizer will:

1. Establish match identity from competition, date, teams, and the registered asset mapping.
2. Detect and read the broadcast scoreboard/match clock on sampled frames.
3. Associate observations with a period and reject invalid or low-confidence readings.
4. Estimate a per-period media-time offset from multiple clock observations using a robust fit.
5. Validate monotonicity, offset stability, period coverage, and reserved event anchors.
6. Export only incidents whose synchronization satisfies a preconfigured confidence and error budget.
7. Record the alignment evidence and automatically reject all remaining incidents.

No low-confidence clip is silently exported as synchronized. Initial clip windows use configurable pre/post-roll values; they are extraction windows, not claims about precise contact frames. Replay discovery and broadcast camera segmentation are deferred until single-segment extraction is validated.

## Export and failure behavior

All processing stages use canonical input and output ordering and deterministic settings. Each export builds in a new staging directory and is promoted to the final output only after validation succeeds. Existing nonempty final outputs are refused, and interrupted staging directories are marked incomplete and never consumed as valid results. Resumable media processing is deferred beyond the metadata milestone. Partial records carry explicit status and exclusion reasons.

The exporter rejects or quarantines:

- Missing or invalid upstream event evidence
- Unsupported label mappings
- Missing rights records for public media
- Hash mismatches, undecodable media, and invalid clip boundaries
- Low-confidence or non-monotonic synchronization
- Duplicate incident IDs or conflicting event consolidation
- Match leakage across splits
- Views of one incident assigned to different splits
- Unknown labels represented as clean supervised targets

Validation failures are quarantined with machine-readable reasons. The pipeline never repairs an unknown label by guessing.

Unsupported cards, advantage ambiguity, invalid single-event fields, orphaned links, and period-5 events affect only their records. Malformed input JSON, missing match metadata, duplicate incident IDs, source hash/commit mismatches, or final cross-record invariant failures abort the export with a nonzero exit status and no promoted final directory.

## Original three-match metadata acceptance contract

This section records the original pilot design, not the scope of the later World Cup scale-up. Current pilot, regression, and scale-up commands are registered in [experiments/README.md](../../experiments/README.md#eventminer-metadata-pilot).

The portable configuration selects match IDs `3930158`, `3857271`, and `3869685`, their corresponding StatsBomb match-metadata documents, and full upstream commit `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The CLI retrieves only the required pinned raw GitHub documents into an ignored local cache outside `original_studio/`; it never follows a mutable branch. It records each raw file's SHA-256 and the upstream agreement version/hash. Previously cached files are hash-checked before reuse.

A successful run creates the new directory selected by `--output-dir` (the configuration default is `artifacts/eventminer/statsbomb-pilot/`) containing:

- `incidents.jsonl`: canonically ordered supervised, unresolved, and excluded root-event records
- `exclusions.csv`: one row per exclusion/unresolved reason with root and match identifiers
- `summary.json`: per-match and total status, sanction, period, and reason counts
- `audit.json`: independent real-data assertions and final schema/cross-record validation results
- `provenance.json`: portable source config hash, resolved inputs, upstream commit/agreement, raw hashes, environment, dirty-worktree status, and source-code revisions

`configs/eventminer_pilot_assertions.json` contains source-fact assertions keyed by event UUID for the known red-card penalty, foul-linked cards, unrelated Bad Behaviour exclusion, period overruns, extra-time handling, and shootout exclusion. These assertions audit fixed upstream facts and are not manual foul annotations. The audit must verify that expected roots and statuses are present and that forbidden events never become supervised. No manual selection or review is part of the run.

Original metadata acceptance required all assertions and validators to pass and a nonzero exit for fatal failures. Repeating the command with two different new `--output-dir` values had to produce byte-identical `incidents.jsonl`, `exclusions.csv`, `summary.json`, and `audit.json`. At this specification stage, provenance comparison canonicalized only the declared run-specific output path and creation timestamp; input hashes, source revisions, configuration identity, and all scientific fields had to remain identical. Current outputs instead declare their own run-specific canonicalization fields, as documented in the experiment registry. Metadata acceptance did not require video, annotation, model training, or scientific performance claims. Automatic synchronization and media verification remained subject to the later video milestone.

## Research controls

Event-derived data is a domain-transfer and pretraining source, not automatically comparable to MVFouls human annotations. Reports must state the observed-decision label contract and the lack of automatically derived No Offence and ambiguous classes.

All evaluations remain match-disjoint. Any external match overlapping the locked MVFouls validation or test cohort is excluded from external training and pretraining. Source-match overlap must be audited before using EventMiner data in a model comparison. Test features and predictions remain locked under the existing project protocol.

The first scientific use is a separate controlled pretraining factor: the same architecture, optimization budget, downstream cohort, seeds, calibration, and selection rule with and without EventMiner pretraining. It is not mixed into the current offence-head correction experiment.

## Verification

This specification uses reusable validators and inline/synthetic checks rather than introducing a new testing framework. Checks cover:

- Foul-linked No Card, Yellow, Red, and Second Yellow mappings
- Exclusion of unrelated Bad Behaviour cards
- Foul committed/won and advantage consolidation
- Explicit unknown No Offence, Between, and VAR behavior
- Period-relative timestamps, injury time, extra time, and shootout exclusion
- Automatic synchronization confidence rejection
- Rights refusal, hashes, decodability, and deterministic exports
- Match-disjoint splitting and view grouping

The metadata pilot uses real StatsBomb matches `3930158`, `3857271`, and `3869685` to exercise a foul-linked red card/penalty, exceptional period overruns, foul cards, unrelated Bad Behaviour, extra time, and shootout handling. These are pipeline-validation cohorts, not model-performance evidence.

The video pilot advances only when authorized footage for a selected match is registered. End-to-end acceptance requires automatic synchronization, decodable clips, reproducible manifests, and no unlicensed public media. Incident counts are reported from actual output rather than promised in advance.

## Original delivery sequence

1. Implement the incident schema, StatsBomb adapter, decision mapping, provenance, and metadata-only CLI.
2. Mine and audit the three named StatsBomb matches and export local metadata outputs; public redistribution remains subject to the source-rights policy.
3. Implement the media registry, rights gate, automatic scoreboard synchronization, and clip extractor.
4. Run the authorized-video pilot and validate reproducible incident manifests.
5. Publish permitted tools, annotations, and media with separate code/data/media licensing and attribution.
6. Evaluate EventMiner pretraining only as a later controlled research factor and connect promoted artifacts to the same inference core.

At specification time, steps 1–2 were the immediate executable milestone. Subsequent completion is recorded in the [original pilot evidence](../research/evidence.md#eventminer-metadata-pilot) and [World Cup scale-up evidence](../research/evidence.md#eventminer-world-cup-2022-scale-up). Steps 3–4 remain conditional on authorized matching footage.

## Non-goals

- No manual annotation or manual synchronization
- No model-generated ground truth
- No inference of No Offence from missing events
- No generic YouTube scraping or unauthorized redistribution
- No claim of independent referee correctness, VAR history, or MVFouls-equivalent severity coverage
- No production API, full-match event detector, or real-time claim in this component
- No test-set evaluation or mixed-factor model experiment

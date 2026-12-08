---
name: football-research
description: Design and audit controlled SoccerNet MVFouls experiments, including label policy, multi-view leakage checks, provenance, and small-compute evaluation. Use when planning, running, or reporting football-referee research.
---

# Football referee research

Use this skill to keep experiments answerable to a research question while producing artifacts that can follow a controlled path into human-in-the-loop deployment.

## Start with the cohort and label policy

- Write down the action inclusion rules before training. The clean three-class cohort uses No Offence, offence with severity 1, and offence with severity 3 or 5; yellow and red sanctions are merged in the historical baseline.
- Treat `Between` and severities 2 and 4 as a declared grey-area policy choice, not missing data. Report excluded and included counts by split.
- Keep offence and sanction targets distinct. If using candidate sets, list exactly which sanctions each annotation permits and score the probability mass on that set.
- Never change the cohort to make two methods comparable after seeing results. Build one manifest and reuse its action IDs.

## Control comparisons and prevent leakage

- Change one factor at a time and keep the backbone, input frames, augmentation, optimization budget, cohort, and selection rule fixed unless one is the factor under study.
- Split and sample by action. All views of an action must stay together. Cluster uncertainty estimates by match so repeated scenes and correlated actions are not treated as independent evidence.
- Fit class weights, calibration, thresholds, and preprocessing statistics on training data only. Use validation for selection; touch test only after the complete method and comparison table are frozen.
- For view masking, distinguish an absent view from a black or zero-valued frame. Apply the same mask during encoding, pooling, and disagreement calculations, and record the available-view pattern.

## Handle imbalance and multi-view evidence

- Report class supports next to balanced accuracy, macro F1, per-class recall, and confusion matrices. Tiny grey or sanction classes make point estimates unstable; show intervals and avoid strong claims.
- Compare class weighting, resampling, and soft supervision only under matched cohorts and budgets. Do not interpret a gain on the majority class as a general improvement.
- Preserve per-view predictions where feasible. Pooling hides disagreement, so view ablations and Jensen-Shannon disagreement should use the same valid-view mask and action cohort.

## Make runs auditable

- Give each run an explicit experiment ID and seed. Retain the source config SHA256, resolved config, code revision or an explicit null, dataset manifest/statistics, checkpoint source, split, environment, and metrics.
- Resolved configs contain absolute evidence paths; they are not portable input configs. Keep portable paths relative to their YAML file.
- Name smoke checks as pipeline validation. A tiny limit, one-step run, or single seed cannot support a scientific conclusion.
- Compare explicitly selected run directories, never whichever directory appears newest. Separate historical records from rewritten-code results and document normalization assumptions.
- Make research artifacts deployable: the exact promoted checkpoint, portable source config, resolved-config evidence, preprocessing version, calibration parameters, thresholds, label map, code revision, and evaluation record must travel together into serving.
- Serving must load and execute the same `src/football_referee/` model and preprocessing core. Do not retrain a shadow deployment model or reimplement transforms in an application adapter.

## Work within small compute

- Audit manifests and labels before launching GPU work. Cache reusable per-view embeddings when the backbone is frozen, prototype lightweight heads on CPU, and use one small GPU pilot to expose implementation problems.
- Spend final GPU runs only on the pre-registered comparison and at least three seeds. Prefer a clear label-policy or uncertainty result over another backbone sweep.
- Publish concise tables, configs, predictions, and a visual demonstration where licensing permits; leave bulky checkpoints and clips in ignored artifact storage.

## Keep deployment separate and faithful

Future FastAPI or other application services belong in `apps/`, with request handling, authentication, upload safety, and operational concerns kept outside the research core. They must reuse the package's checkpoint loading, transforms, view masks, label policy, calibration, and abstention logic rather than duplicate them. Preserve uncertainty in prediction responses so a human reviewer can see when the model abstains. Follow `docs/production-roadmap.md` for the production track; this skill continues to govern experimental design and scientific claims.

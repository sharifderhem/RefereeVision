# RefereeVision

**Multi-view intelligence for football referee decision support.**

RefereeVision combines reproducible research on multi-view foul classification with a production-quality inference path for human-in-the-loop review. The current model classifies supplied action clips with SoccerNet MVFouls and a shared VideoMAE backbone. It does not detect events in full matches, no API is implemented, and no real-time claim has been benchmarked.

## Research-preview release

**Current release: `research-preview`.** Project code is available under the [MIT License](LICENSE); third-party assets and dependencies are covered separately in [NOTICE.md](NOTICE.md).

This is a source research preview, not a turnkey reproduction package or a production-ready service. A fresh clone does not contain `original_studio/`, local `data/` or `artifacts/`, dataset clips, feature caches, checkpoints, or raw/derived StatsBomb annotations. Users must supply authorized datasets and model assets, configure local paths, and rebuild manifests and features using the [fresh-clone prerequisites and registered commands](experiments/README.md#fresh-clone-prerequisites-and-order).

Selected results are available in [validation-summary.csv](results/comparisons/validation-summary.csv) and [test-summary.csv](results/comparisons/test-summary.csv). Referenced run and report paths are local artifact references, not bundled downloads.

Each action contains one or more camera clips. The model encodes every clip, pools the view features, and predicts one of three classes:

| ID | Class | Annotation mapping |
|---|---|---|
| 0 | No Offence | `Offence = No offence` |
| 1 | Offence - No Card | `Offence = Offence`, `Severity = 1.0` |
| 2 | Offence - Card | `Severity = 3.0` or `5.0`; yellow and red cards are merged |

Actions labelled `Between`, intermediate severity values `2.0` and `4.0`, unlabelled actions, and actions without local clips are excluded from the historical clean three-class cohort. BoundaryVAR instead declares severity 2/4 and `Between` as explicit grey-area policies. See [research evidence and current status](docs/research/evidence.md) for usable-data totals and all numerical findings.

## Current status

- **Research:** development evidence does not support a promotable clean-safety model, and full-backbone adaptation remains compute-inconclusive. Exactly one sealed test evaluation has completed. Both frozen directional rules returned **ACCEPT** independently: one for severity-2 NLL and one for ensemble AURC relative to the individual mean. These are narrow statistical decisions, not model promotion. Observed recalls were **0/22 No Offence** and **0/5 Red**, so the deployment judgment remains absolute clean-safety inadequacy. No further test tuning, rerun, or test-driven development is permitted. The [canonical evidence document](docs/research/evidence.md) owns study results and defines [facts, frozen decisions, and interpretations](docs/research/evidence.md#terminology-facts-decisions-and-interpretations).
- **Production:** the package includes experimental BoundaryVAR inference, typed review contracts, and a strict promoted-artifact loader. No checkpoint has been promoted, no calibrated deployment artifact exists, and API/UI work remains blocked by the [production roadmap](docs/production-roadmap.md).
- **EventMiner:** the independently audited 397-match international expansion is complete, extending the separately preserved 64-match World Cup 2022 cohort. These remain metadata pipeline validation, not video training examples or model-performance evidence. See [canonical expansion evidence](docs/research/evidence.md#eventminer-international-tournaments-expansion), the [World Cup evidence](docs/research/evidence.md#eventminer-world-cup-2022-scale-up), and the [dated design specification](docs/spark/2026-12-10-automated-referee-event-mining-design.md).

## Project layout

```text
configs/default.yaml            Preserved default CLI configuration
configs/experiments/           Complete, named experiment configurations
src/football_referee/         Reusable model, preprocessing, training, evaluation, and reporting core
experiments/                  Thin entry points, comparisons, and experiment registry
apps/api/                     Planned future FastAPI adapter; not implemented
results/comparisons/          Selected small, versionable result tables
artifacts/                    Run outputs, caches, and bulky files (not versioned)
docs/research/evidence.md      Canonical research evidence and current status
docs/research-roadmap.md       BoundaryVAR methodology and future work
docs/production-roadmap.md     Staged human-review and inference-service plan
docs/research/boundaryvar-review/
                               Literature positioning and claim boundaries
AGENTS.md                      Operational and research rules
.agents/skills/football-research/SKILL.md
                               Project research protocol
original_studio/               Local-only preserved assets; absent from fresh clones
pyproject.toml                 Package and dependency definitions
uv.lock                        Locked dependency versions
```

In a working tree with the preserved assets, the default configuration reads the sole dataset copy from `original_studio/Data/SoccerNet/mvfouls` and the baseline checkpoint from `original_studio/checkpoints/final_model`. Never duplicate clips or modify anything under `original_studio/`. Fresh clones must supply authorized assets and local configurations as described above. YAML paths are resolved relative to the YAML file, so run commands from the project root. Absolute paths in a run's `resolved_config.yaml` are provenance evidence, not portable configuration.

## Setup and data audit

Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/) are required.

```bash
uv sync
uv run football-referee audit-data
```

Check the result against the [usable MVFouls totals](docs/research/evidence.md#usable-mvfouls-data).

### Downloading a separate copy

The default `download-data` configuration points into the preserved tree and is intentionally unsafe. The command refuses any destination inside an `original_studio` path. A new download requires explicit approval, a separate configuration, and a destination outside `original_studio/`; do not edit `configs/default.yaml` for this purpose.

After creating that configuration and receiving approval:

```bash
uv sync --extra data
uv run football-referee --config path/to/separate-download.yaml download-data
```

Provide the SoccerNet password through the `SOCCERNET_PASSWORD` environment variable rather than storing it in YAML or shell history.

## Basic CLI quickstart

Evaluate the preserved baseline:

```bash
uv run football-referee evaluate
uv run football-referee evaluate --split valid --batch-size 2
uv run football-referee evaluate --limit 10 --output-dir artifacts/smoke-evaluation
uv run football-referee evaluate --checkpoint path/to/checkpoint
```

Train with the preserved defaults or continue from compatible three-class weights:

```bash
uv run football-referee train
uv run football-referee train --init-checkpoint original_studio/checkpoints/final_model
uv run football-referee train --resume-from-checkpoint artifacts/runs/default/seed-42/RUN_ID/checkpoints/checkpoint-STEP
```

A short pipeline check, not a scientific experiment:

```bash
uv run football-referee train --limit 4 --max-steps 1 --output-dir artifacts/smoke-training
```

Use validation for model and hyperparameter selection. Run test only after all choices and the comparison table are frozen. Named configurations, explicit-run comparisons, artifact layouts, and all study commands are registered in [experiments/README.md](experiments/README.md).

## Research and production ownership

- [Research evidence](docs/research/evidence.md): canonical data totals, historical baseline, current status, and exact study outcomes.
- [Experiment registry](experiments/README.md): configurations, purposes, commands, and reproduction instructions.
- [Research roadmap](docs/research-roadmap.md): label policy, losses, evaluation methodology, future comparisons, and deferred work.
- [BoundaryVAR positioning](docs/research/boundaryvar-review/positioning.md): primary-source review, prior art, novelty limits, and claim boundaries.
- [Production roadmap](docs/production-roadmap.md): promoted-artifact contract, human-review stages, future API, operational requirements, and release gates.

BoundaryVAR uses binary offence and conditional sanction heads with candidate-set supervision for ambiguous annotations. Its candidate-mass NLL is established; any contribution lies in the integrated referee label policy, safety evaluation, and view analysis. No current result establishes reviewer benefit, production readiness, or deployment safety.

EventMiner records StatsBomb-observed referee decisions with explicit provenance and rights controls. It does not infer independent foul truth or No Offence from missing events. Video synchronization and extraction remain subject to authorized matching footage; no generic YouTube downloader is included. Run instructions are in the [experiment registry](experiments/README.md#eventminer-metadata-pilot).

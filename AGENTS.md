# Football referee project guide

## Dual-track goal

- Pursue both novel, rigorous research and a production-quality inference path. The research core must remain reproducible; deployed inference must consume the same model, preprocessing, configuration, calibration, and provenance artifacts.
- The current model classifies supplied action clips. It does not perform full-match event detection, and no API is implemented yet. Follow `docs/research-roadmap.md` and `docs/production-roadmap.md` for the respective tracks.
- Keep reusable model, preprocessing, and evaluation logic in `src/football_referee/`; files in `experiments/` must remain thin entry points or analysis tools.
- Future services belong in `apps/` and must reuse the package core rather than duplicate model or preprocessing logic. Production work is in scope when implementing that track.
- `https://github.com/sharifderhem/backend_skill` may be used as a scoped FastAPI/backend checklist for the future API layer, not as model-research guidance. It has no license, so do not copy its text.
- Avoid unnecessary SQLite, persistence, or additional service layers until actual requirements exist.

## Preserved assets and operational safety

- `original_studio/` is read-only. Never edit, move, or delete its source, checkpoints, or data.
- The only SoccerNet MVFouls dataset copy is `original_studio/Data/SoccerNet/mvfouls`. Reference it in place and never duplicate clips.
- The default `download-data` destination is unsafe because it targets the preserved tree. Downloads require a separate configuration and destination outside `original_studio/`, plus explicit approval.
- EventMiner's pinned StatsBomb cache belongs in ignored `data/eventminer/`, and its local outputs belong in ignored `artifacts/eventminer/`; neither may be placed under `original_studio/`. These metadata runs are pipeline validation, not model-performance evidence.
- StatsBomb attribution and its Public Data User Agreement apply. Do not publish upstream JSON, derived annotations, or media unless the applicable terms or written permission allow redistribution; public media additionally require rights and hash records.
- Preserve `configs/default.yaml` and the existing `football-referee` CLI commands. Run commands from the repository root. YAML paths are relative to the YAML file, not the current directory.
- Do not create a test suite during this restructure. Keep credentials in environment variables and generated artifacts out of version control.
- Follow the project research skill at `.agents/skills/football-research/SKILL.md` for experiment design and reporting. Record numerical outcomes and current research status in `docs/research/evidence.md`, the canonical evidence source.

## Experiment protocol

1. State a hypothesis and change one factor per controlled comparison.
2. Select models and hyperparameters on validation only. Freeze all choices before evaluating test, and use identical action cohorts for compared methods.
3. Use multiple seeds for final claims. Report balanced accuracy, macro F1, per-class recall, and a confusion matrix; accuracy alone is insufficient.
4. Give every run an explicit directory and retain its resolved config, source hash, code revision when available, seed, split, and checkpoint provenance.
5. Distinguish historical results from results produced by rewritten code. Do not imply that they are interchangeable.
6. Keep smoke checks separate from scientific results.

Use `docs/research/evidence.md` for usable-cohort totals, the historical baseline, study results, and current research status. Historical preserved results are reference values, not newly reproduced results from rewritten code.

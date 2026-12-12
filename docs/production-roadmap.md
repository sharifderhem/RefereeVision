# Production roadmap

## Goal and current boundary

Build a production-quality inference path from the same reproducible research core, beginning with **clip-level human-in-the-loop decision support**. The current model classifies already isolated action clips; it does **not** detect fouls or other events in a full match. It must not be presented as an autonomous referee, a full-match system, or a demonstrated real-time service. No application service is implemented yet.

The deployment track must reuse `src/football_referee/` for model construction, transforms, view handling, evaluation semantics, and checkpoint loading. Application code should adapt requests and responses, never maintain a second inference implementation.

## Stage 0: define a promotable inference artifact

Before building an application, freeze a deployment candidate containing:

- The exact model checkpoint and model/configuration hashes.
- Portable source config plus resolved-config evidence, code revision, label map, preprocessing/frame settings, and available-view policy.
- Validation and frozen-test evaluation records, cohort definitions, class supports, and known failure modes.
- Calibration parameters, uncertainty method, abstention thresholds, and the validation data/version used to select them.
- A semantic model version and compatibility contract for request and response schemas.

Promotion must select an explicit run, never the newest directory. Serving must load this same artifact and provenance rather than silently choosing different weights, transforms, thresholds, or calibration.

The package now contains versioned artifact/prediction/review contracts and experimental/promoted BoundaryVAR inference loaders. Promoted loading fails closed on incompatible source, cache, preprocessing, calibration, abstention, or serving identities. No real artifact has been promoted and no application service exists; these foundations do not waive the validation and frozen-test evidence required above.

## Stage 1: clip-level human-in-the-loop decision support

Start with a local or tightly controlled review workflow for a small set of uploaded views belonging to one action. Show the predicted class, calibrated probabilities, uncertainty, available views, and per-view disagreement where supported. An uncertain or out-of-contract input should produce an explicit **abstain / needs review** outcome rather than a forced decision.

The reviewer remains responsible for the final judgment. The interface should make the three-class label merge and current clean/grey limitations visible, and BoundaryVAR should expose offence and conditional sanction uncertainty separately once implemented. Capture operational feedback without retaining uploaded videos by default.

Exit criteria:

- The served prediction matches an offline evaluation invocation on the same checkpoint, config, views, and preprocessing.
- Provenance, uncertainty, and abstention behavior are visible and auditable.
- Typical and boundary-case clips have been reviewed for usability, including missing views, ambiguous offences, and low-confidence cases.
- Retention, reviewer workflow, and responsible-use expectations are documented before broader exposure.

## Stage 2: polished multi-view demo and API

Implement the future service under `apps/api/` with FastAPI when this stage begins. It must call the existing `build_model`, video transforms, checkpoint configuration, view masks, and calibration/abstention logic from the package core. A polished demo may consume this API, but interface code must not duplicate inference.

### API contract

Provide versioned, machine-readable endpoints:

- `GET /healthz`: process liveness only; it must not claim the model is ready.
- `GET /readyz`: model and calibration are loaded, required artifacts are readable, and inference capacity is available.
- `GET /version`: API schema version, model version, checkpoint identifier/hash, config SHA256, code revision, preprocessing version, label map, and calibration/abstention version.
- `POST /v1/predictions`: one action with its associated video views, returning class probabilities or an abstention, uncertainty/disagreement details, warnings, and model/config/calibration provenance.

Assign or validate a request ID at the boundary, return it in the response, and propagate it through logs and metrics. Define validation errors, timeout responses, overload responses, and abstention as distinct outcomes. Version incompatible schema or model changes.

### Upload and file safety

Start with conservative configurable limits, initially proposed as at most **4 views per action, 64 MiB per video, 128 MiB per request, and 30 seconds per video**. Enforce limits while streaming and again after decoding; compressed size alone is insufficient. Allow only explicitly supported video containers/codecs, verify actual content rather than trusting a filename or MIME header, and reject extra or missing views according to the action contract.

Never use a client filename as a filesystem path. Generate server-side names beneath a request-specific temporary directory and reject traversal, absolute paths, links, and unexpected file types. Prefer not accepting archives initially. If archive support is later required, resolve every member beneath the extraction root and reject traversal, links, nested archives, excessive member counts, and excessive expanded size.

Use bounded decoder work and frame counts. Remove temporary files in success, validation failure, timeout, cancellation, and exception paths. Do not write uploads into `original_studio/` or the research dataset tree.

### Timeouts, GPU capacity, and memory

- Apply separate upload, decode, queue, inference, and total-request deadlines; cancellation must stop queued work where possible and clean temporary data.
- Serialize GPU inference initially with a bounded semaphore and a small request queue. Apply backpressure with an explicit `429` or `503` response instead of allowing unbounded queued requests.
- Start with one GPU worker and a queue capacity of 8 as engineering defaults to validate, not guaranteed capacity. Keep batches and decoded frame buffers bounded.
- Set host and GPU memory limits, avoid loading duplicate model copies per request, and define behavior for out-of-memory errors, worker restart, and graceful shutdown.
- Decode and inference must not block the application event loop; bound CPU worker pools as well as GPU work.

### Observability, privacy, and exposure

Emit structured logs and metrics containing request ID, model version, status/abstention reason, view count, validated byte/duration ranges, decode time, queue time, inference time, total latency, and memory pressure where available. Monitor error rate, queue depth, timeouts, GPU utilization/memory, and prediction/abstention distributions for drift.

Do not store videos, decoded frames, raw client paths, or credentials by default. If temporary retention is later requested, require a separate retention policy, access controls, deletion schedule, and disclosure. Avoid putting sensitive payloads in URLs or logs.

Exposed deployments require authentication and authorization, transport security, explicit CORS and host settings, request/rate limits, and separation of administrative from prediction access. A local demo is not an exemption once it is reachable by untrusted users.

## Production budgets and quality gates

The following are **initial release budgets to validate on named reference hardware**, not benchmark results:

| Area | Initial gate |
|---|---|
| Latency | For a contract-valid four-view action, target p95 end-to-end inference below 10 seconds and p99 below 15 seconds, with upload time reported separately. |
| Queueing | Bound the queue at 8 requests; define a 10-second maximum queue wait before an explicit overload response. |
| Memory | Keep peak GPU allocation below 80% of reference-device capacity and host memory within the configured worker limit, without unbounded growth across repeated requests. |
| Robustness | Malformed, oversized, unsupported, truncated, and adversarial inputs receive controlled 4xx responses with no uncaught exception, GPU job, or temporary-file leak. |
| Reliability | Readiness fails when artifacts or inference capacity are unavailable; cancellation, timeout, worker restart, and graceful shutdown pass repeated fault-injection checks. |
| Correctness | Online/offline predictions and provenance match on a frozen representative cohort; calibration and abstention outputs are checked against their validation contract. |
| Security/privacy | Authentication/authorization and rate limits pass negative tests, paths cannot escape temporary storage, and default logs contain no video payload or secret. |
| Performance | Load and soak runs meet the agreed latency, memory, throughput, and cleanup budgets without queue or memory growth. |

Revise budgets only through documented requirements and measurements. Before release, add appropriate unit, integration, security, load, and failure-recovery checks around the application adapter while keeping the scientific evaluation protocol unchanged. Containerize only when implementation starts, with pinned dependencies, a non-root runtime, explicit resource limits, health checks, and reproducible artifact mounting. Do not add SQLite unless persistence is an actual requirement; the initial prediction service should remain stateless.

No real-time claim is justified until representative end-to-end latency and throughput benchmarks pass on stated hardware. No full-match claim is justified until the separate detection problem below is implemented and evaluated.

## Stage 3: full-match event detection, much later

Full-match support is a different research and engineering project. It requires temporal event detection/localization before clip classification, long-video ingestion, tracking or association across views where needed, event-level datasets and metrics, duplicate-event handling, and evaluation of missed and false events over time. Streaming operation would additionally require buffering, incremental processing, latency/throughput targets, and operational recovery.

Only after those capabilities and benchmarks exist should the project consider a full-match or real-time claim. The clip classifier remains the decision-support component downstream of detection, not the detector itself.

## Optional backend_skill guidance

[backend_skill](https://github.com/sharifderhem/backend_skill) can serve as an optional checklist when designing the FastAPI application boundary. Its FastAPI/SQLite emphasis is not a model-research methodology and does not justify adding persistence or extra service layers here. The repository has no license, so its text must not be copied. Experimental design remains governed by `.agents/skills/football-research/SKILL.md`, while this roadmap governs the future inference service.

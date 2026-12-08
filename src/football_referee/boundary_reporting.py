from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


BOUNDARY_METHODS = ("candidate", "soft", "hard", "clean_only")
PRIMARY_METHODS = ("candidate", "soft")
DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_BOOTSTRAP_SEED = 20261208

RUN_COLUMNS = [
    "method",
    "seed",
    "severity_2_support",
    "severity_2_joint_candidate_nll",
    "severity_2_out_of_set_error",
    "clean_support",
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "historical_support",
    "clean_historical_balanced_accuracy",
    "clean_historical_macro_f1",
    "clean_no_offence_recall",
    "best_epoch",
    "smoke",
    "test_evaluated",
    "run_complete",
    "provenance_complete",
    "scientific_run_valid",
    "validation_split",
    "audit_issues",
    "pipeline_validation_only",
    "config_sha256",
    "code_revision",
    "run_path",
]
PAIRED_COLUMNS = [
    "seed",
    "candidate_severity_2_joint_candidate_nll",
    "soft_severity_2_joint_candidate_nll",
    "candidate_minus_soft_joint_candidate_nll",
    "candidate_severity_2_out_of_set_error",
    "soft_severity_2_out_of_set_error",
    "candidate_minus_soft_out_of_set_error",
    "candidate_smoke",
    "soft_smoke",
    "candidate_run",
    "soft_run",
]
CLEAN_PAIRED_COLUMNS = [
    "seed",
    "candidate_clean_joint_balanced_accuracy",
    "soft_clean_joint_balanced_accuracy",
    "candidate_minus_soft_clean_joint_balanced_accuracy",
    "candidate_smoke",
    "soft_smoke",
    "candidate_run",
    "soft_run",
]


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"Required JSON record does not exist: {path}")
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _metric(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric or null")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric or null") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite or null")
    return result


def _nested(record: dict, *keys: str) -> Any:
    value: Any = record
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _yaml_record(path: Path, issues: list[str]) -> dict:
    if not path.is_file():
        issues.append(f"Missing resolved config: {path}")
        return {}
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        issues.append(f"Unreadable resolved config {path}: {error}")
        return {}
    if not isinstance(value, dict):
        issues.append(f"Resolved config is not a mapping: {path}")
        return {}
    return value


def _json_record(path: Path, issues: list[str], label: str) -> dict:
    if not path.is_file():
        issues.append(f"Missing {label}: {path}")
        return {}
    try:
        return _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        issues.append(f"Unreadable {label} {path}: {error}")
        return {}


def _safe_metric(value: Any, name: str, issues: list[str]) -> float | None:
    try:
        return _metric(value, name)
    except ValueError as error:
        issues.append(str(error))
        return None


def _safe_support(value: Any, name: str, issues: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        issues.append(f"Invalid {name}: {value!r}")
        return None
    return value


def _partition_fingerprints(record: dict, split_summary: dict, issues: list[str]) -> dict | None:
    containers = [record.get("partition_fingerprints"), split_summary.get("partition_fingerprints")]
    for container in containers:
        if isinstance(container, dict):
            fit = container.get("fit")
            calibration = container.get("calibration")
            if fit is not None and calibration is not None:
                return {"fit": str(fit), "calibration": str(calibration)}
            issues.append("Partition fingerprint record is incomplete; both fit and calibration are required")
            return None
    for container in (record, split_summary):
        fit = container.get("fit_partition_fingerprint", container.get("fit_match_fingerprint"))
        calibration = container.get(
            "calibration_partition_fingerprint", container.get("calibration_match_fingerprint")
        )
        if fit is not None and calibration is not None:
            return {"fit": str(fit), "calibration": str(calibration)}
    train = split_summary.get("train")
    if isinstance(train, dict):
        found = {}
        for name in ("fit", "calibration"):
            partition = train.get(name)
            if isinstance(partition, dict):
                for key in ("partition_fingerprint", "action_fingerprint", "fingerprint"):
                    if partition.get(key) is not None:
                        found[name] = str(partition[key])
                        break
        if len(found) == 2:
            return found
        if found:
            issues.append("Partition fingerprint record is incomplete; both fit and calibration are required")
    return None


def _audit_cache(
    split_name: str,
    expected_split: str,
    run_cache: Any,
    source_cache: Any,
    config_cache_path: Any,
    input_dim: Any,
) -> tuple[dict, list[str]]:
    issues = []
    run_cache = run_cache if isinstance(run_cache, dict) else {}
    source_cache = source_cache if isinstance(source_cache, dict) else {}
    if not run_cache:
        issues.append(f"run.json has no {split_name} cache provenance")
    if not source_cache:
        issues.append(f"source.json has no {split_name} cache provenance")
    if run_cache and source_cache and run_cache != source_cache:
        issues.append(f"run.json and source.json {split_name} cache provenance differ")
    cache = run_cache or source_cache
    for field in ("path", "sha256", "cache_id", "actions", "embedding_shape"):
        if cache.get(field) is None:
            issues.append(f"{split_name} cache provenance is missing {field}")
    if not _is_sha256(cache.get("sha256")):
        issues.append(f"{split_name} cache provenance has no valid file SHA256")
    if config_cache_path and cache.get("path"):
        if Path(str(config_cache_path)).expanduser().resolve() != Path(str(cache["path"])).expanduser().resolve():
            issues.append(f"resolved_config and cache records identify different {split_name} cache paths")
    cache_path = Path(str(cache.get("path", ""))).expanduser()
    sidecar_record = cache.get("sidecar") if isinstance(cache.get("sidecar"), dict) else {}
    if not sidecar_record:
        issues.append(f"{split_name} cache provenance has no sidecar record")
    sidecar_path_value = sidecar_record.get("path")
    if not sidecar_path_value and cache.get("path"):
        sidecar_path_value = str(cache_path.with_suffix(".provenance.json"))
    sidecar_path = Path(str(sidecar_path_value)).expanduser().resolve() if sidecar_path_value else None
    if sidecar_path is None or not sidecar_path.is_file():
        issues.append(f"Missing {split_name} cache provenance sidecar: {sidecar_path}")
        sidecar = {}
    else:
        if cache.get("path") and sidecar_path != cache_path.resolve().with_suffix(".provenance.json"):
            issues.append(f"{split_name} cache sidecar path does not match the cache path")
        sidecar = _json_record(sidecar_path, issues, f"{split_name} cache sidecar")
        recorded_sidecar_sha = sidecar_record.get("sha256")
        if not _is_sha256(recorded_sidecar_sha):
            issues.append(f"{split_name} cache sidecar record has no valid SHA256")
        elif sidecar and _sha256(sidecar_path) != recorded_sidecar_sha:
            issues.append(f"{split_name} cache sidecar SHA256 differs from its provenance record")

    identity = sidecar.get("cache_identity") if isinstance(sidecar.get("cache_identity"), dict) else {}
    if not identity:
        issues.append(f"{split_name} cache sidecar has no cache_identity")
    split = sidecar.get("split", identity.get("split"))
    if split != expected_split:
        issues.append(f"{split_name} cache split is {split!r}; expected {expected_split!r}")
    partial = bool(
        sidecar.get("partial")
        or sidecar.get("smoke_cache")
        or sidecar.get("smoke")
        or sidecar.get("pipeline_validation_only")
        or sidecar.get("limit") is not None
        or identity.get("limit") is not None
    )
    if partial:
        issues.append(f"{split_name} cache is marked partial/smoke")
    if cache.get("cache_id") and sidecar.get("cache_sha256"):
        if str(cache["cache_id"]) != str(sidecar["cache_sha256"]):
            issues.append(f"{split_name} cache_id differs from the sidecar cache identity SHA256")
    if sidecar.get("cache_file") and cache.get("path"):
        if str(sidecar["cache_file"]) != cache_path.name:
            issues.append(f"{split_name} cache sidecar cache_file does not match the recorded cache")

    identity_backbone = identity.get("backbone") if isinstance(identity.get("backbone"), dict) else {}
    identity_transform = identity.get("transform") if isinstance(identity.get("transform"), dict) else {}
    backbone = sidecar.get("backbone") if isinstance(sidecar.get("backbone"), dict) else {}
    if not identity_backbone or identity_backbone.get("name") is None:
        issues.append(f"{split_name} cache sidecar has no extractor backbone identity")
    if not identity_transform:
        issues.append(f"{split_name} cache sidecar has no extractor transform identity")
    if not backbone:
        issues.append(f"{split_name} cache sidecar has no resolved backbone record")
    if backbone and backbone.get("frozen") is not True:
        issues.append(f"{split_name} cache extractor is not explicitly recorded as frozen")
    if backbone and identity_backbone and backbone.get("name") != identity_backbone.get("name"):
        issues.append(f"{split_name} cache requested and resolved backbone names differ")
    requested_revision = identity_backbone.get("requested_revision", identity_backbone.get("revision"))
    resolved_revision = backbone.get("resolved_revision", backbone.get("revision"))
    if backbone.get("requested_revision") != requested_revision:
        issues.append(f"{split_name} cache requested and identity backbone revisions differ")
    if resolved_revision != identity_backbone.get("resolved_revision", identity_backbone.get("revision")):
        issues.append(f"{split_name} cache resolved and identity backbone revisions differ")
    top_transform = sidecar.get("transform") if isinstance(sidecar.get("transform"), dict) else {}
    if top_transform and identity_transform and top_transform != identity_transform:
        issues.append(f"{split_name} cache top-level and identity transforms differ")
    hidden_size = backbone.get("hidden_size")
    if hidden_size is not None and input_dim is not None and int(hidden_size) != int(input_dim):
        issues.append(f"{split_name} extractor hidden size does not match model.input_dim")
    extractor = {
        "name": identity_backbone.get("name"),
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "frozen": backbone.get("frozen"),
        "hidden_size": hidden_size,
        "transform": identity_transform or top_transform,
    }
    return {
        "sha256": cache.get("sha256"),
        "cache_id": cache.get("cache_id"),
        "split": split,
        "partial": partial,
        "sidecar_path": str(sidecar_path) if sidecar_path is not None else None,
        "extractor": extractor,
    }, issues


def _refresh_run_audit(row: dict) -> None:
    audit = row["audit"]
    issues = [*audit["completeness_issues"], *audit["provenance_issues"], *audit["general_issues"]]
    audit["issues"] = issues
    row["run_complete"] = not audit["completeness_issues"]
    row["provenance_complete"] = not audit["provenance_issues"]
    row["scientific_run_valid"] = not issues
    row["audit_issues"] = json.dumps(issues)
    row["pipeline_validation_only"] = bool(row["smoke"] or issues)


def _add_run_issue(row: dict, message: str, kind: str = "completeness") -> None:
    row["audit"][f"{kind}_issues"].append(message)
    _refresh_run_audit(row)


def _load_run(run_dir: str | Path) -> tuple[dict, dict]:
    run_path = Path(run_dir).expanduser().resolve()
    completeness = []
    provenance = []
    general = []
    if not run_path.is_dir():
        completeness.append(f"Run directory does not exist: {run_path}")
    record = _json_record(run_path / "run.json", completeness, "run record")
    resolved = _yaml_record(run_path / "resolved_config.yaml", provenance)
    source_record = _json_record(run_path / "source.json", provenance, "source record")
    metadata = _json_record(run_path / "model_metadata.json", completeness, "model metadata")
    split_summary = _json_record(run_path / "split_summary.json", provenance, "split summary")
    embedded_split = record.get("split_summary") if isinstance(record.get("split_summary"), dict) else {}
    if split_summary and embedded_split and split_summary != embedded_split:
        provenance.append("run.json and split_summary.json records differ")
    if not split_summary and embedded_split:
        split_summary = embedded_split
        if provenance and provenance[-1].startswith("Missing split summary"):
            provenance.pop()

    method = record.get("method", resolved.get("method", "unknown"))
    if method not in BOUNDARY_METHODS:
        completeness.append(f"Unsupported BoundaryVAR method: {method!r}")
    seed = record.get("seed", _nested(resolved, "training", "seed"))
    if isinstance(seed, bool) or not isinstance(seed, int):
        completeness.append(f"Run record must contain an integer training seed: {seed!r}")
        seed = None
    if resolved.get("method") != method:
        provenance.append("run.json and resolved_config methods differ")
    if _nested(resolved, "training", "seed") != seed:
        provenance.append("run.json and resolved_config training seeds differ")

    best = _nested(record, "metrics", "best")
    if not isinstance(best, dict):
        completeness.append("run.json has no best-checkpoint metrics at metrics.best")
        best = {}
    primary_support = _safe_support(_nested(best, "primary_severity_2", "support"), "severity-2 support", completeness)
    clean_support = _safe_support(_nested(best, "clean", "support"), "clean support", completeness)
    historical_support = _safe_support(
        _nested(best, "clean", "historical_three_class", "support"), "historical support", completeness
    )
    best_epoch = record.get("best_epoch")
    if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 1:
        completeness.append(f"Run has no valid selected best_epoch: {best_epoch!r}")
        best_epoch = None
    if record.get("best_checkpoint_restored") is not True:
        completeness.append("Run does not record best_checkpoint_restored=true")
    if not str(record.get("run_id", "")):
        completeness.append("Run record has no run_id")
    checkpoint = record.get("best_checkpoint")
    if not checkpoint or not (run_path / str(checkpoint)).is_file():
        completeness.append(f"Selected best checkpoint is missing: {checkpoint}")

    smoke = bool(
        record.get("smoke")
        or record.get("pipeline_validation_only")
        or _nested(resolved, "training", "smoke")
        or split_summary.get("smoke")
        or split_summary.get("limit") is not None
    )
    if smoke:
        general.append("Run is marked smoke/pipeline validation or uses an action limit")
    test_evaluated = record.get("test_evaluated") is True
    if test_evaluated:
        general.append("Run is marked test_evaluated=true")
    elif record.get("test_evaluated") is not False:
        provenance.append("Run does not explicitly record test_evaluated=false")
    run_split = record.get("split")
    if run_split is not None and run_split not in {"validation", "valid"}:
        general.append(f"Run evaluation split is {run_split!r}; expected validation")
    if _nested(best, "selection", "metric") not in {None, "validation_severity_2_joint_candidate_nll"}:
        general.append("Best-checkpoint selection metric is not validation severity-2 joint candidate NLL")

    run_source = record.get("source") if isinstance(record.get("source"), dict) else {}
    if not run_source:
        provenance.append("run.json has no source provenance")
    if not source_record.get("source_config") or not _is_sha256(source_record.get("config_sha256")):
        provenance.append("source.json lacks source_config or a valid config SHA256")
    if not isinstance(source_record.get("source_files_sha256"), dict) or not source_record.get("source_files_sha256"):
        provenance.append("source.json has no source file SHA256 records")
    for field in ("source_config", "config_sha256", "code_revision"):
        if run_source and source_record and run_source.get(field) != source_record.get(field):
            provenance.append(f"run.json and source.json source provenance differ for {field}")

    factor_paths = {
        "model.input_dim": ("model", "input_dim"),
        "model.hidden_dim": ("model", "hidden_dim"),
        "model.dropout": ("model", "dropout"),
        "model.pooling": ("model", "pooling"),
        "training.epochs": ("training", "epochs"),
        "training.batch_size": ("training", "batch_size"),
        "training.learning_rate": ("training", "learning_rate"),
        "training.weight_decay": ("training", "weight_decay"),
        "training.calibration_fraction": ("training", "calibration_fraction"),
        "training.split_seed": ("training", "split_seed"),
        "training.deterministic": ("training", "deterministic"),
    }
    factors = {name: _nested(resolved, *path) for name, path in factor_paths.items()}
    factors["architecture"] = metadata.get("architecture")
    for name, value in factors.items():
        if value is None:
            provenance.append(f"Controlled factor is missing: {name}")
    for name in ("input_dim", "hidden_dim", "dropout", "pooling"):
        if metadata.get(name) != factors[f"model.{name}"]:
            provenance.append(f"model_metadata and resolved_config differ for {name}")
    if record.get("split_seed") != factors["training.split_seed"]:
        provenance.append("run.json and resolved_config split seeds differ")
    if split_summary.get("split_seed") != factors["training.split_seed"]:
        provenance.append("split_summary and resolved_config split seeds differ")
    if split_summary.get("calibration_fraction") != factors["training.calibration_fraction"]:
        provenance.append("split_summary and resolved_config calibration fractions differ")

    caches = record.get("caches") if isinstance(record.get("caches"), dict) else {}
    cache_audits = {}
    for split_name, source_key, expected_split in (
        ("train", "train_cache", "train"),
        ("validation", "validation_cache", "validation"),
    ):
        cache_audits[split_name], cache_issues = _audit_cache(
            split_name,
            expected_split,
            caches.get(split_name),
            source_record.get(source_key),
            _nested(resolved, "data", source_key),
            factors["model.input_dim"],
        )
        provenance.extend(cache_issues)
    train_extractor = cache_audits["train"]["extractor"]
    validation_extractor = cache_audits["validation"]["extractor"]
    if train_extractor != validation_extractor:
        provenance.append("Training and validation cache extractor identities differ")
    fingerprints = _partition_fingerprints(record, split_summary, provenance)

    source = run_source or source_record
    row = {
        "method": method,
        "seed": seed,
        "severity_2_support": primary_support,
        "severity_2_joint_candidate_nll": _safe_metric(
            _nested(best, "primary_severity_2", "joint_candidate_nll"),
            f"{method} seed {seed} severity-2 joint candidate NLL",
            completeness,
        ),
        "severity_2_out_of_set_error": _safe_metric(
            _nested(best, "primary_severity_2", "out_of_set_error"),
            f"{method} seed {seed} severity-2 out-of-set error",
            completeness,
        ),
        "clean_support": clean_support,
        "clean_joint_balanced_accuracy": _safe_metric(
            _nested(best, "clean", "joint", "balanced_accuracy"),
            f"{method} seed {seed} clean joint balanced accuracy",
            completeness,
        ),
        "clean_joint_macro_f1": _safe_metric(
            _nested(best, "clean", "joint", "macro_f1"),
            f"{method} seed {seed} clean joint macro F1",
            completeness,
        ),
        "historical_support": historical_support,
        "clean_historical_balanced_accuracy": _safe_metric(
            _nested(best, "clean", "historical_three_class", "balanced_accuracy"),
            f"{method} seed {seed} clean historical balanced accuracy",
            completeness,
        ),
        "clean_historical_macro_f1": _safe_metric(
            _nested(best, "clean", "historical_three_class", "macro_f1"),
            f"{method} seed {seed} clean historical macro F1",
            completeness,
        ),
        "clean_no_offence_recall": _safe_metric(
            _nested(best, "clean", "joint", "per_class_recall", "No Offence"),
            f"{method} seed {seed} clean No Offence recall",
            completeness,
        ),
        "best_epoch": best_epoch,
        "smoke": smoke,
        "test_evaluated": test_evaluated,
        "run_complete": False,
        "provenance_complete": False,
        "scientific_run_valid": False,
        "validation_split": cache_audits["validation"]["split"] or run_split,
        "audit_issues": "[]",
        "pipeline_validation_only": True,
        "config_sha256": source.get("config_sha256"),
        "code_revision": source.get("code_revision"),
        "run_path": str(run_path),
        "audit": {
            "completeness_issues": completeness,
            "provenance_issues": provenance,
            "general_issues": general,
            "issues": [],
            "controlled_factors": factors,
            "caches": cache_audits,
            "partition_fingerprints": fingerprints,
        },
    }
    _refresh_run_audit(row)
    return row, record


def _difference(candidate: float | None, soft: float | None) -> float | None:
    if candidate is None or soft is None:
        return None
    return candidate - soft


def _paired_rows(runs: dict[tuple[str, int], dict], seeds: list[int]) -> tuple[list[dict], list[dict]]:
    primary = []
    clean = []
    for seed in seeds:
        candidate = runs[("candidate", seed)]
        soft = runs[("soft", seed)]
        primary.append(
            {
                "seed": seed,
                "candidate_severity_2_joint_candidate_nll": candidate["severity_2_joint_candidate_nll"],
                "soft_severity_2_joint_candidate_nll": soft["severity_2_joint_candidate_nll"],
                "candidate_minus_soft_joint_candidate_nll": _difference(
                    candidate["severity_2_joint_candidate_nll"], soft["severity_2_joint_candidate_nll"]
                ),
                "candidate_severity_2_out_of_set_error": candidate["severity_2_out_of_set_error"],
                "soft_severity_2_out_of_set_error": soft["severity_2_out_of_set_error"],
                "candidate_minus_soft_out_of_set_error": _difference(
                    candidate["severity_2_out_of_set_error"], soft["severity_2_out_of_set_error"]
                ),
                "candidate_smoke": candidate["smoke"],
                "soft_smoke": soft["smoke"],
                "candidate_run": candidate["run_path"],
                "soft_run": soft["run_path"],
            }
        )
        clean.append(
            {
                "seed": seed,
                "candidate_clean_joint_balanced_accuracy": candidate["clean_joint_balanced_accuracy"],
                "soft_clean_joint_balanced_accuracy": soft["clean_joint_balanced_accuracy"],
                "candidate_minus_soft_clean_joint_balanced_accuracy": _difference(
                    candidate["clean_joint_balanced_accuracy"], soft["clean_joint_balanced_accuracy"]
                ),
                "candidate_smoke": candidate["smoke"],
                "soft_smoke": soft["smoke"],
                "candidate_run": candidate["run_path"],
                "soft_run": soft["run_path"],
            }
        )
    return primary, clean


def _aggregate(rows: list[dict], value_columns: list[str]) -> dict:
    result: dict[str, Any] = {
        "seed_count": len(rows),
        "seeds": [row["seed"] for row in rows],
        "is_three_seed_aggregate": len(rows) == 3,
    }
    for column in value_columns:
        undefined_seeds = [row["seed"] for row in rows if row[column] is None]
        result[column] = {
            "mean": (
                float(np.mean([row[column] for row in rows], dtype=np.float64))
                if rows and not undefined_seeds
                else None
            ),
            "undefined_seeds": undefined_seeds,
        }
    return result


def _parse_bool(value: str, field: str, path: Path, line_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid {field} at {path}:{line_number}: {value!r}")


def _prediction_metrics(run: dict) -> dict[str, Any]:
    path = Path(run["run_path"]) / "predictions.csv"
    if not path.is_file():
        raise ValueError(f"Required predictions file does not exist: {path}")
    rows: list[tuple[str, str, float, float]] = []
    clean_rows: list[tuple[str, str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {
            "action_id",
            "match_id",
            "cohort",
            "supervision_mask",
            "candidate_set",
            "candidate_nll",
            "out_of_set_error",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            cohort = raw["cohort"].strip()
            if cohort == "clean":
                action_id = raw["action_id"].strip()
                match_id = raw["match_id"].strip()
                if not action_id or not match_id:
                    raise ValueError(f"Empty clean action_id or match_id at {path}:{line_number}")
                clean_rows.append((action_id, match_id))
                continue
            if cohort != "severity_2":
                continue
            if not _parse_bool(raw["supervision_mask"], "supervision_mask", path, line_number):
                continue
            if not raw["candidate_set"].strip() or not raw["candidate_nll"].strip():
                continue
            if not raw["out_of_set_error"].strip():
                raise ValueError(f"Missing out_of_set_error for eligible row at {path}:{line_number}")
            action_id = raw["action_id"].strip()
            match_id = raw["match_id"].strip()
            if not action_id or not match_id:
                raise ValueError(f"Empty action_id or match_id at {path}:{line_number}")
            try:
                nll = float(raw["candidate_nll"])
                out_of_set = float(raw["out_of_set_error"])
            except ValueError as error:
                raise ValueError(f"Invalid prediction metric at {path}:{line_number}") from error
            if not math.isfinite(nll) or nll < 0.0:
                raise ValueError(f"candidate_nll must be finite and non-negative at {path}:{line_number}")
            if not math.isfinite(out_of_set) or out_of_set not in {0.0, 1.0}:
                raise ValueError(f"out_of_set_error must be 0 or 1 at {path}:{line_number}")
            rows.append((action_id, match_id, nll, out_of_set))

    signature = [(action_id, match_id) for action_id, match_id, _, _ in rows]
    if len(signature) != len(set(signature)):
        raise ValueError(f"Duplicate severity-2 action_id/match_id rows in {path}")
    signature.sort()
    if len(clean_rows) != len(set(clean_rows)):
        raise ValueError(f"Duplicate clean action_id/match_id rows in {path}")
    clean_rows.sort()
    matches = sorted({match_id for _, match_id, _, _ in rows})
    match_indices = {match_id: index for index, match_id in enumerate(matches)}
    counts = np.zeros(len(matches), dtype=np.int64)
    nll_sums = np.zeros(len(matches), dtype=np.float64)
    out_sums = np.zeros(len(matches), dtype=np.float64)
    for _, match_id, nll, out_of_set in rows:
        index = match_indices[match_id]
        counts[index] += 1
        nll_sums[index] += nll
        out_sums[index] += out_of_set
    support = len(rows)
    observed_nll = float(np.mean([row[2] for row in rows])) if rows else None
    observed_out = float(np.mean([row[3] for row in rows])) if rows else None
    if run["clean_support"] != len(clean_rows):
        raise ValueError(
            f"{path} has {len(clean_rows)} clean rows but run.json records {run['clean_support']}; "
            "the best-checkpoint artifacts do not match"
        )
    if run["severity_2_support"] != support:
        raise ValueError(
            f"{path} has {support} eligible severity-2 rows but run.json records "
            f"{run['severity_2_support']}; the best-checkpoint artifacts do not match"
        )
    for observed, recorded, name in (
        (observed_nll, run["severity_2_joint_candidate_nll"], "joint candidate NLL"),
        (observed_out, run["severity_2_out_of_set_error"], "out-of-set error"),
    ):
        if observed is None or recorded is None:
            if observed is not recorded:
                raise ValueError(f"{path} and run.json disagree about undefined {name}")
        elif not math.isclose(observed, recorded, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError(f"{path} does not reproduce run.json best-checkpoint {name}")
    return {
        "path": str(path),
        "signature": signature,
        "clean_signature": clean_rows,
        "matches": matches,
        "counts": counts,
        "nll_sums": nll_sums,
        "out_sums": out_sums,
        "support": support,
        "observed_nll": observed_nll,
        "observed_out": observed_out,
    }


def _bootstrap_unavailable(reasons: list[str], resamples: int, bootstrap_seed: int, status: str = "unavailable") -> dict:
    return {
        "status": status,
        "reason": "; ".join(reasons),
        "reasons": reasons,
        "resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
    }


def _match_cluster_bootstrap(
    runs: dict[tuple[str, int], dict],
    seeds: list[int],
    resamples: int,
    bootstrap_seed: int,
    prediction_data: dict[tuple[str, int], dict] | None = None,
    blocked_reasons: list[str] | None = None,
) -> dict:
    if resamples < 1:
        raise ValueError("Bootstrap resamples must be positive")
    reasons = list(blocked_reasons or [])
    if not seeds:
        reasons.append("No unambiguous candidate/soft seed pairs are available")
        return _bootstrap_unavailable(reasons, resamples, bootstrap_seed)
    if prediction_data is None:
        prediction_data = {}
        for method in PRIMARY_METHODS:
            for seed in seeds:
                if (method, seed) not in runs:
                    reasons.append(f"Missing explicit run for {method} seed {seed}")
                    continue
                try:
                    prediction_data[(method, seed)] = _prediction_metrics(runs[(method, seed)])
                except (OSError, ValueError) as error:
                    reasons.append(f"Predictions unavailable for {method} seed {seed}: {error}")
    for method in PRIMARY_METHODS:
        for seed in seeds:
            if (method, seed) not in runs:
                reasons.append(f"Missing unambiguous run for {method} seed {seed}")
            elif (method, seed) not in prediction_data:
                reasons.append(f"Compatible predictions unavailable for {method} seed {seed}")
    if reasons:
        return _bootstrap_unavailable(reasons, resamples, bootstrap_seed)

    first = prediction_data[("candidate", seeds[0])]
    if first["support"] == 0:
        if any(data["support"] for data in prediction_data.values()):
            reasons.append("Eligible severity-2 cohorts differ: some primary runs have zero support")
            return _bootstrap_unavailable(reasons, resamples, bootstrap_seed)
        return _bootstrap_unavailable(
            ["No eligible supervised severity-2 prediction rows are available"],
            resamples,
            bootstrap_seed,
            status="undefined",
        )

    reference_signature = first["signature"]
    reference_matches = first["matches"]
    for key, data in prediction_data.items():
        if data["signature"] != reference_signature or data["matches"] != reference_matches:
            reasons.append(
                "Paired bootstrap requires identical eligible severity-2 action_id/match_id cohorts "
                f"across methods and seeds; {key} differs"
            )
    if reasons:
        return _bootstrap_unavailable(reasons, resamples, bootstrap_seed)

    match_count = len(reference_matches)
    reference_counts = first["counts"]
    rng = np.random.default_rng(bootstrap_seed)
    nll_replicates = np.empty(resamples, dtype=np.float64)
    out_replicates = np.empty(resamples, dtype=np.float64)
    for replicate in range(resamples):
        sampled_matches = rng.integers(0, match_count, size=match_count)
        multiplicities = np.bincount(sampled_matches, minlength=match_count)
        support = int(multiplicities @ reference_counts)
        if support < 1:
            raise RuntimeError("Internal error: a match-cluster replicate has no actions")
        nll_seed_deltas = []
        out_seed_deltas = []
        for seed in seeds:
            candidate = prediction_data[("candidate", seed)]
            soft = prediction_data[("soft", seed)]
            candidate_nll = float(multiplicities @ candidate["nll_sums"]) / support
            soft_nll = float(multiplicities @ soft["nll_sums"]) / support
            candidate_out = float(multiplicities @ candidate["out_sums"]) / support
            soft_out = float(multiplicities @ soft["out_sums"]) / support
            nll_seed_deltas.append(candidate_nll - soft_nll)
            out_seed_deltas.append(candidate_out - soft_out)
        nll_replicates[replicate] = float(np.mean(nll_seed_deltas))
        out_replicates[replicate] = float(np.mean(out_seed_deltas))

    observed = {
        "joint_candidate_nll": float(
            np.mean(
                [
                    prediction_data[("candidate", seed)]["observed_nll"]
                    - prediction_data[("soft", seed)]["observed_nll"]
                    for seed in seeds
                ]
            )
        ),
        "out_of_set_error": float(
            np.mean(
                [
                    prediction_data[("candidate", seed)]["observed_out"]
                    - prediction_data[("soft", seed)]["observed_out"]
                    for seed in seeds
                ]
            )
        ),
    }
    intervals = {}
    for name, values in (
        ("joint_candidate_nll", nll_replicates),
        ("out_of_set_error", out_replicates),
    ):
        lower, upper = np.percentile(values, [2.5, 97.5])
        intervals[name] = {
            "candidate_minus_soft": observed[name],
            "lower_95": float(lower),
            "upper_95": float(upper),
        }
    warnings = []
    if match_count == 1:
        warnings.append("Only one eligible match is present; the cluster bootstrap interval is degenerate.")
    elif match_count < 5:
        warnings.append("Fewer than five eligible matches are present; the interval is unstable.")
    if first["support"] < 30:
        warnings.append("Fewer than 30 eligible severity-2 actions per run; treat this as small-support evidence.")

    return {
        "status": "computed",
        "method": "paired match-cluster bootstrap",
        "resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
        "interval": "percentile 95%",
        "eligible_matches": match_count,
        "eligible_actions_per_run": first["support"],
        "seeds": seeds,
        "sampling": (
            "Sample eligible match IDs with replacement to the original match count; include every action "
            "from each sampled match on every draw, preserving duplicate match/action multiplicities. "
            "Use the same draw for candidate and soft at every seed, then average seed-level deltas."
        ),
        "independence_note": "Seeds and severity-2 subset rows are not treated as independent actions.",
        "candidate_minus_soft": intervals,
        "warnings": warnings,
    }


def _run_label(row: dict) -> str:
    return f"{row['method']} seed={row['seed']} ({row['run_path']})"


def _cross_run_audit(rows: list[dict], prediction_data: dict[str, dict]) -> dict:
    reasons = []
    if not rows:
        return {"compatible": False, "reasons": ["No runs were supplied"]}
    reference = rows[0]
    reference_factors = reference["audit"]["controlled_factors"]
    factor_names = sorted({name for row in rows for name in row["audit"]["controlled_factors"]})
    factor_results = {}
    for name in factor_names:
        expected = reference_factors.get(name)
        mismatches = [
            _run_label(row)
            for row in rows[1:]
            if row["audit"]["controlled_factors"].get(name) != expected
        ]
        factor_results[name] = {"reference": expected, "mismatches": mismatches}
        if mismatches:
            reasons.append(f"Controlled factor {name} differs from {_run_label(reference)}: {mismatches}")

    cache_results = {}
    for split_name in ("train", "validation"):
        expected = reference["audit"]["caches"][split_name]["sha256"]
        mismatches = [
            _run_label(row)
            for row in rows[1:]
            if row["audit"]["caches"][split_name]["sha256"] != expected
        ]
        extractor_expected = reference["audit"]["caches"][split_name]["extractor"]
        extractor_mismatches = [
            _run_label(row)
            for row in rows[1:]
            if row["audit"]["caches"][split_name]["extractor"] != extractor_expected
        ]
        cache_results[split_name] = {
            "sha256": expected,
            "sha256_mismatches": mismatches,
            "extractor_identity": extractor_expected,
            "extractor_mismatches": extractor_mismatches,
        }
        if mismatches:
            reasons.append(f"{split_name} cache file SHA256 differs across runs: {mismatches}")
        if extractor_mismatches:
            reasons.append(f"{split_name} cache extractor identity differs across runs: {extractor_mismatches}")

    fingerprint_values = [row["audit"]["partition_fingerprints"] for row in rows]
    fingerprint_status = "not_recorded"
    if any(value is not None for value in fingerprint_values):
        if any(value is None for value in fingerprint_values):
            reasons.append("Fit/calibration partition fingerprints are available for only some runs")
            fingerprint_status = "incomplete"
        else:
            fingerprint_status = "compatible"
            for name in ("fit", "calibration"):
                expected = fingerprint_values[0][name]
                mismatches = [
                    _run_label(row)
                    for row, value in zip(rows[1:], fingerprint_values[1:], strict=True)
                    if value[name] != expected
                ]
                if mismatches:
                    reasons.append(f"{name} partition fingerprint differs across runs: {mismatches}")
                    fingerprint_status = "mismatch"

    cohort_results = {}
    for cohort, signature_key in (("clean", "clean_signature"), ("severity_2", "signature")):
        missing = [_run_label(row) for row in rows if row["run_path"] not in prediction_data]
        available = [(row, prediction_data[row["run_path"]]) for row in rows if row["run_path"] in prediction_data]
        mismatches = []
        empty = False
        reference_signature = None
        if available:
            reference_signature = available[0][1][signature_key]
            empty = not reference_signature
            mismatches = [
                _run_label(row)
                for row, data in available[1:]
                if data[signature_key] != reference_signature
            ]
        if missing:
            reasons.append(f"{cohort} action/match cohort audit is unavailable for: {missing}")
        if mismatches:
            reasons.append(f"{cohort} action_id+match_id signatures differ across runs: {mismatches}")
        if empty and not mismatches and not missing:
            reasons.append(f"{cohort} action_id+match_id signature is empty in every run")
        cohort_results[cohort] = {
            "support": len(reference_signature) if reference_signature is not None else None,
            "missing_predictions": missing,
            "mismatches": mismatches,
            "identical": bool(available) and not missing and not mismatches and not empty,
        }
    return {
        "compatible": not reasons,
        "reference_run": reference["run_path"],
        "controlled_factors": factor_results,
        "caches": cache_results,
        "partition_fingerprints": {
            "status": fingerprint_status,
            "values": {row["run_path"]: row["audit"]["partition_fingerprints"] for row in rows},
        },
        "prediction_cohorts": cohort_results,
        "reasons": reasons,
    }


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(handle: Any, columns: list[str], rows: list[dict]) -> None:
    handle.write("| " + " | ".join(columns) + " |\n")
    handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(_display(row.get(column)) for column in columns) + " |\n")
    handle.write("\n")


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def _aggregate_markdown_row(aggregate: dict, source: dict[str, str]) -> dict:
    row: dict[str, Any] = {"seed": f"mean ({aggregate['seed_count']} seeds)"}
    for output_column, aggregate_column in source.items():
        row[output_column] = aggregate[aggregate_column]["mean"]
    return row


def write_boundary_comparison(
    run_dirs: list[str | Path],
    output_prefix: str | Path,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[Path]:
    if not run_dirs:
        raise ValueError("At least one explicit --run directory is required")
    loaded = [_load_run(run_dir) for run_dir in run_dirs]
    rows = [row for row, _ in loaded]
    grouped: dict[tuple[str, int], list[dict]] = {}
    for row in rows:
        if row["method"] in BOUNDARY_METHODS and isinstance(row["seed"], int):
            grouped.setdefault((row["method"], row["seed"]), []).append(row)
    protocol_reasons = []
    runs = {}
    for key, group in grouped.items():
        if len(group) > 1:
            protocol_reasons.append(
                f"Ambiguous duplicate explicit runs for method={key[0]} seed={key[1]}; "
                f"no paired run was selected from {[row['run_path'] for row in group]}"
            )
        else:
            runs[key] = group[0]

    methods = sorted({str(row["method"]) for row in rows})
    missing_primary = [method for method in PRIMARY_METHODS if not any(method == key[0] for key in runs)]
    if missing_primary:
        protocol_reasons.append(f"Primary paired comparison lacks unambiguous candidate/soft runs: {missing_primary}")
    candidate_seeds = {seed for method, seed in runs if method == "candidate"}
    soft_seeds = {seed for method, seed in runs if method == "soft"}
    primary_seeds = sorted(candidate_seeds & soft_seeds)
    if not primary_seeds:
        protocol_reasons.append("Candidate and soft runs have no unambiguous paired seeds in common")

    primary_pairs, clean_pairs = _paired_rows(runs, primary_seeds)
    primary_aggregate = _aggregate(
        primary_pairs,
        [
            "candidate_severity_2_joint_candidate_nll",
            "soft_severity_2_joint_candidate_nll",
            "candidate_minus_soft_joint_candidate_nll",
            "candidate_severity_2_out_of_set_error",
            "soft_severity_2_out_of_set_error",
            "candidate_minus_soft_out_of_set_error",
        ],
    )
    clean_aggregate = _aggregate(
        clean_pairs,
        [
            "candidate_clean_joint_balanced_accuracy",
            "soft_clean_joint_balanced_accuracy",
            "candidate_minus_soft_clean_joint_balanced_accuracy",
        ],
    )

    all_prediction_data = {}
    for row in rows:
        try:
            all_prediction_data[row["run_path"]] = _prediction_metrics(row)
        except (OSError, ValueError) as error:
            _add_run_issue(row, f"Prediction audit failed: {error}")
    cross_run_audit = _cross_run_audit(rows, all_prediction_data)
    primary_prediction_data = {
        (method, seed): all_prediction_data[runs[(method, seed)]["run_path"]]
        for method in PRIMARY_METHODS
        for seed in primary_seeds
        if (method, seed) in runs and runs[(method, seed)]["run_path"] in all_prediction_data
    }
    bootstrap = _match_cluster_bootstrap(
        runs,
        primary_seeds,
        resamples,
        bootstrap_seed,
        prediction_data=primary_prediction_data,
    )

    reasons = [f"{_run_label(row)}: {issue}" for row in rows for issue in row["audit"]["issues"]]
    reasons.extend(protocol_reasons)
    reasons.extend(cross_run_audit["reasons"])
    if set(methods) != set(BOUNDARY_METHODS):
        reasons.append(
            "The complete controlled comparison requires candidate, soft, hard, and clean_only; "
            f"supplied methods are {methods}."
        )
    method_seeds = {method: {seed for run_method, seed in runs if run_method == method} for method in methods}
    reference_seeds = set(primary_seeds)
    if len(primary_seeds) != 3 or candidate_seeds != soft_seeds:
        reasons.append("The primary scientific aggregate requires exactly three matched candidate/soft seeds.")
    if any(seeds != reference_seeds for seeds in method_seeds.values()):
        reasons.append("Methods do not all have the same explicit seed set as the primary comparison.")
    scientific = not reasons and bootstrap["status"] == "computed"
    if bootstrap["status"] != "computed":
        reasons.append(f"The primary match-cluster bootstrap is {bootstrap['status']}: {bootstrap['reason']}")
        scientific = False
    comparison_label = "controlled validation comparison" if scientific else "DEVELOPMENT-ONLY / INCOMPATIBLE OR PARTIAL COMPARISON"

    result = {
        "format_version": 2,
        "comparison": {
            "label": comparison_label,
            "scientific_claims_allowed": scientific,
            "pipeline_validation_only": not scientific,
            "reasons": reasons,
            "methods": methods,
            "primary_methods": list(PRIMARY_METHODS),
            "primary_seeds": primary_seeds,
            "test_evaluated": any(row["test_evaluated"] for row in rows),
            "test_evaluation_performed_by_this_tool": False,
            "selection_metrics": "run.json metrics.best only; no final-epoch or newest-run selection",
        },
        "scientific_audit": cross_run_audit,
        "runs": rows,
        "paired_candidate_minus_soft": {
            "per_seed": primary_pairs,
            "aggregate": primary_aggregate,
            "match_cluster_bootstrap": bootstrap,
        },
        "clean_balanced_accuracy_candidate_minus_soft": {
            "per_seed": clean_pairs,
            "aggregate": clean_aggregate,
        },
    }

    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        Path(f"{prefix}.csv"),
        Path(f"{prefix}.paired.csv"),
        Path(f"{prefix}.clean-balanced-accuracy.csv"),
        Path(f"{prefix}.json"),
        Path(f"{prefix}.md"),
    ]
    _write_csv(paths[0], RUN_COLUMNS, rows)
    _write_csv(paths[1], PAIRED_COLUMNS, primary_pairs)
    _write_csv(paths[2], CLEAN_PAIRED_COLUMNS, clean_pairs)
    with paths[3].open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    with paths[4].open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR validation comparison\n\n")
        if scientific:
            handle.write("**CONTROLLED VALIDATION COMPARISON. No test evaluation was performed.**\n\n")
        else:
            handle.write(
                "**DEVELOPMENT-ONLY / INCOMPATIBLE OR PARTIAL COMPARISON — "
                "NO SCIENTIFIC CLAIMS ARE SUPPORTED.**\n\n"
            )
            for reason in reasons:
                handle.write(f"- {reason}\n")
            handle.write("\nAll explicitly supplied runs, including smoke and incompatible runs, remain in the tables below.\n\n")

        handle.write("## Scientific compatibility audit\n\n")
        handle.write(f"Reference explicit run: `{cross_run_audit['reference_run']}`\n\n")
        handle.write(
            f"Fit/calibration partition fingerprints: **{cross_run_audit['partition_fingerprints']['status']}** "
            "(compared when available).\n\n"
        )
        cohort_rows = []
        for cohort, values in cross_run_audit["prediction_cohorts"].items():
            cohort_rows.append(
                {
                    "cohort": cohort,
                    "identical_action_match_signature": values["identical"],
                    "support": values["support"],
                    "missing_predictions": len(values["missing_predictions"]),
                    "mismatched_runs": len(values["mismatches"]),
                }
            )
        _markdown_table(
            handle,
            ["cohort", "identical_action_match_signature", "support", "missing_predictions", "mismatched_runs"],
            cohort_rows,
        )

        handle.write("## Per-run best-checkpoint metrics\n\n")
        _markdown_table(handle, RUN_COLUMNS, rows)

        handle.write("## Candidate minus soft: primary severity-2 metrics\n\n")
        primary_markdown_rows = list(primary_pairs)
        primary_markdown_rows.append(
            _aggregate_markdown_row(
                primary_aggregate,
                {
                    "candidate_severity_2_joint_candidate_nll": "candidate_severity_2_joint_candidate_nll",
                    "soft_severity_2_joint_candidate_nll": "soft_severity_2_joint_candidate_nll",
                    "candidate_minus_soft_joint_candidate_nll": "candidate_minus_soft_joint_candidate_nll",
                    "candidate_severity_2_out_of_set_error": "candidate_severity_2_out_of_set_error",
                    "soft_severity_2_out_of_set_error": "soft_severity_2_out_of_set_error",
                    "candidate_minus_soft_out_of_set_error": "candidate_minus_soft_out_of_set_error",
                },
            )
        )
        _markdown_table(handle, PAIRED_COLUMNS, primary_markdown_rows)

        handle.write("## Candidate minus soft: clean joint balanced accuracy\n\n")
        clean_markdown_rows = list(clean_pairs)
        clean_markdown_rows.append(
            _aggregate_markdown_row(
                clean_aggregate,
                {
                    "candidate_clean_joint_balanced_accuracy": "candidate_clean_joint_balanced_accuracy",
                    "soft_clean_joint_balanced_accuracy": "soft_clean_joint_balanced_accuracy",
                    "candidate_minus_soft_clean_joint_balanced_accuracy": (
                        "candidate_minus_soft_clean_joint_balanced_accuracy"
                    ),
                },
            )
        )
        _markdown_table(handle, CLEAN_PAIRED_COLUMNS, clean_markdown_rows)

        handle.write("## Paired match-cluster bootstrap\n\n")
        if bootstrap["status"] == "computed":
            bootstrap_rows = []
            for metric, label in (
                ("joint_candidate_nll", "severity-2 joint candidate NLL"),
                ("out_of_set_error", "severity-2 out-of-set error"),
            ):
                values = bootstrap["candidate_minus_soft"][metric]
                bootstrap_rows.append(
                    {
                        "metric": label,
                        "candidate_minus_soft": values["candidate_minus_soft"],
                        "lower_95": values["lower_95"],
                        "upper_95": values["upper_95"],
                        "resamples": bootstrap["resamples"],
                        "bootstrap_seed": bootstrap["bootstrap_seed"],
                        "matches": bootstrap["eligible_matches"],
                        "actions_per_run": bootstrap["eligible_actions_per_run"],
                    }
                )
            _markdown_table(
                handle,
                [
                    "metric",
                    "candidate_minus_soft",
                    "lower_95",
                    "upper_95",
                    "resamples",
                    "bootstrap_seed",
                    "matches",
                    "actions_per_run",
                ],
                bootstrap_rows,
            )
            handle.write(f"{bootstrap['sampling']}\n\n")
            handle.write(f"{bootstrap['independence_note']}\n\n")
            for warning in bootstrap["warnings"]:
                handle.write(f"**Caveat:** {warning}\n\n")
        else:
            handle.write(f"**{bootstrap['status'].title()}:** {bootstrap['reason']}\n\n")
    return paths

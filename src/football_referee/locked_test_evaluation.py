from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .boundary_model import BoundaryVARModel, load_boundary_checkpoint, save_boundary_checkpoint
from .boundary_training import (
    BoundaryCache,
    _cohort_mask,
    boundary_metrics,
    load_and_validate_cache_provenance,
    load_boundary_cache,
    load_boundary_run,
    predict_boundary_cache,
)
from .config import load_config
from .direct_joint import (
    DirectJointError,
    _canonical_hash,
    _check,
    _clean_probability_quality,
    _compare_records,
    _confusion_rows,
    _environment_record,
    _flatten_metrics,
    _is_sha256,
    _nested,
    _normalized_report_for_repeat,
    _read_json,
    _read_saved_predictions,
    _read_yaml,
    _sha256,
    _verify_artifact_manifest,
    _write_artifact_manifest,
    _write_csv,
    _write_json,
    _write_predictions,
)
from .ensemble_review import tie_group_risk_coverage
from .features import _read_manifest, cache_features
from .objectives import JOINT_LABELS
from .runtime import environment_info, new_run_id, source_provenance


PROTOCOL_CANONICAL_SHA256 = "4a9d80c86f7716189e73d2de599f51c192700758f382c526ca832cd26dfbd239"
RUN_KEYS = ("candidate42", "candidate43", "candidate44", "soft42", "soft43", "soft44")
CANDIDATE_KEYS = RUN_KEYS[:3]
SOFT_KEYS = RUN_KEYS[3:]
RUN_FILE_FIELDS = {
    "best.safetensors": "checkpoint_sha256",
    "predictions.csv": "predictions_sha256",
    "best_metrics.json": "best_metrics_sha256",
    "run.json": "run_json_sha256",
    "resolved_config.yaml": "resolved_config_sha256",
    "source.json": "source_sha256",
    "split_summary.json": "split_summary_sha256",
    "training_provenance.json": "training_provenance_sha256",
    "model_metadata.json": "model_metadata_sha256",
}
LockedTestError = DirectJointError


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _implementation_source(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package / "direct_joint.py",
        package / "ensemble_review.py",
        package / "boundary_training.py",
        package / "boundary_model.py",
        package / "objectives.py",
        package / "features.py",
        package / "transforms.py",
        package / "video.py",
        package / "config.py",
        package / "runtime.py",
        package.parents[1] / "experiments" / "cache_features.py",
        package.parents[1] / "experiments" / "run_locked_test_evaluation.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


def load_locked_test_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = _canonical_hash(config)
    _check(canonical == PROTOCOL_CANONICAL_SHA256, "The immutable locked-test protocol differs from the pre-registered configuration")
    _check(config["experiment"]["id"] == "boundaryvar-locked-test" and config["experiment"]["status"] == "pre_registered_pre_test", "Unexpected experiment/status")
    _check(config["audit"]["outcomes_computed"] is False and config["approval"]["test_outcomes_computed"] is False, "Pre-test outcome lock changed")
    _check(config["evaluation"]["device"] == "cpu" and config["evaluation"]["offline"].startswith("Hugging Face"), "Evaluation device/offline policy changed")
    _check(config["evaluation"]["revision"] == "dc740ceda42fce44faed2ea03c6d447db72f6af9", "Backbone revision changed")
    _check(config["hypotheses"]["bootstrap"]["seed"] == 20261220 and config["hypotheses"]["bootstrap"]["replicates"] == 10000, "Bootstrap settings changed")
    _check(config["test_cohort"]["actions"] == 297 and config["test_cohort"]["matches"] == 28 and config["test_cohort"]["clips"] == 695, "Test support changed")
    _check([run["key"] for run in config["inputs"]["runs"]] == list(RUN_KEYS), "Run registry changed")
    for run in config["inputs"]["runs"]:
        _check(set(RUN_FILE_FIELDS.values()) <= set(run), f"{run['key']}: run hash registry incomplete")
        _check(all(_is_sha256(run[field]) for field in RUN_FILE_FIELDS.values()), f"{run['key']}: invalid run hash")
    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_config_sha256"] = canonical
    for key in ("study_root", "study_manifest", "study_config", "study_orchestrator", "train_manifest", "validation_manifest", "validation_cache", "test_manifest", "test_root", "extraction_config"):
        config["inputs"][key] = str((config_path.parent / config["inputs"][key]).resolve())
    config["inputs"]["validation_provenance"] = str(Path(config["inputs"]["validation_cache"]).with_suffix(".provenance.json"))
    config["inputs"]["test_annotations"] = str(Path(config["inputs"]["test_root"]) / "annotations.json")
    for run in config["inputs"]["runs"]:
        run["run_dir"] = str((config_path.parent / run["run_dir"]).resolve())
    for section in ("audit", "smoke"):
        config[section]["output_root"] = str((config_path.parent / config[section]["output_root"]).resolve())
    return config


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    registry = {}
    for key, hash_key in (
        ("study_manifest", "study_manifest_sha256"),
        ("study_config", "study_config_sha256"),
        ("study_orchestrator", "study_orchestrator_sha256"),
        ("train_manifest", "train_manifest_sha256"),
        ("validation_manifest", "validation_manifest_sha256"),
        ("validation_cache", "validation_cache_sha256"),
        ("validation_provenance", "validation_provenance_sha256"),
        ("test_manifest", "test_manifest_sha256"),
        ("test_annotations", "test_annotations_sha256"),
        ("extraction_config", "extraction_config_sha256"),
    ):
        path = Path(config["inputs"][key])
        _check(path.is_file(), f"Required input is missing: {key}")
        observed = _sha256(path)
        _check(observed == config["inputs"][hash_key], f"SHA256 mismatch for {key}")
        registry[key] = {"path": str(path), "sha256": observed}
    for run in config["inputs"]["runs"]:
        run_dir = Path(run["run_dir"])
        _check(run_dir.is_dir() and run_dir.name == run["run_id"], f"{run['key']}: run directory differs")
        for filename, field in RUN_FILE_FIELDS.items():
            path = run_dir / filename
            _check(path.is_file(), f"{run['key']}: missing {filename}")
            observed = _sha256(path)
            _check(observed == run[field], f"{run['key']}: SHA256 mismatch for {filename}")
            registry[f"{run['key']}/{filename}"] = {"path": str(path), "sha256": observed}
    return registry


def _extraction_recipe(config: dict[str, Any]) -> dict[str, Any]:
    evaluation = config["evaluation"]
    return {
        "source_config": config["inputs"]["extraction_config"],
        "source_config_sha256": config["inputs"]["extraction_config_sha256"],
        "source_sha256": config["inputs"]["extraction_source_sha256"],
        "data_root": str(Path(config["inputs"]["test_root"]).parent),
        "read_only_test_root": config["inputs"]["test_root"],
        "manifest": config["inputs"]["test_manifest"],
        "manifest_sha256": config["inputs"]["test_manifest_sha256"],
        "backbone": evaluation["backbone"],
        "revision": evaluation["revision"],
        "offline": True,
        "frames": 16,
        "frame_size": 224,
        "transform": "existing evaluation VideoTransform",
        "batch_size": 2,
        "view_chunk_size": 4,
        "inference_batch_size": 64,
        "device": "cpu",
        "dtype": "float32",
        "shape": [297, 4, 768],
        "evaluation_performed": False,
        "invocations": 1,
    }


def _audit_test_metadata(config: dict[str, Any]) -> dict[str, Any]:
    records = _read_manifest(Path(config["inputs"]["test_manifest"]))
    _check(len(records) == 297, "Test action support differs")
    _check(all(str(record["split"]) == "test" for record in records), "Test manifest contains another split")
    action_ids = [int(record["action_id"]) for record in records]
    _check(len(set(action_ids)) == 297 and action_ids != list(range(297)), "Test action IDs must be exact noncontiguous numeric IDs")
    match_ids = [record["match_id"] for record in records]
    _check(len(set(match_ids)) == 28, "Test match support differs")
    cohorts = {}
    for cohort in ("clean", "severity_2", "severity_4", "between"):
        rows = [record for record in records if record["cohort"] == cohort]
        cohorts[cohort] = {
            "actions": len(rows),
            "matches": len({record["match_id"] for record in rows}),
            "clips": sum(len(record["views"]) for record in rows),
        }
    clean_labels = [record["joint_label"] for record in records if record["cohort"] == "clean"]
    clean_support = [clean_labels.count(index) for index in range(4)]
    expected = config["test_cohort"]
    _check(cohorts["clean"] == {"actions": 248, "matches": 28, "clips": 582} and clean_support == [22, 153, 68, 5], "Clean test support differs")
    _check(cohorts["severity_2"] == {"actions": 30, "matches": 16, "clips": 68}, "Severity-2 support differs")
    _check(cohorts["severity_4"] == {"actions": 4, "matches": 4, "clips": 10}, "Severity-4 support differs")
    _check(cohorts["between"] == {"actions": 15, "matches": 12, "clips": 35}, "Between support differs")
    for record in records:
        candidates = record["joint_candidate_set"]
        if record["cohort"] == "severity_2":
            _check(candidates == [1, 2], "Severity-2 candidate set differs")
        elif record["cohort"] == "severity_4":
            _check(candidates == [2, 3], "Severity-4 candidate set differs")
        elif record["cohort"] == "between":
            _check(candidates is None and record["supervision_mask"] is False, "Between candidate/supervision differs")
        else:
            _check(candidates == [record["joint_label"]], "Clean singleton candidate differs")
    _check(sum(record["supervision_mask"] for record in records) == 282, "Overall supervised support differs")
    other_matches = set()
    for key in ("train_manifest", "validation_manifest"):
        other_matches.update(record["match_id"] for record in _read_manifest(Path(config["inputs"][key])))
    _check(not other_matches & set(match_ids), "Test matches overlap train/validation")
    test_root = Path(config["inputs"]["test_root"]).resolve()
    raw_root = test_root.parent
    raw_hashes = {}
    for record in records:
        for view in record["views"]:
            relative = Path(view["path"])
            path = (raw_root / relative).resolve()
            _check(not relative.is_absolute() and ".." not in relative.parts and raw_root in path.parents and test_root in path.parents and path.is_file(), f"Missing/unsafe raw clip: {relative}")
            raw_hashes[relative.as_posix()] = _sha256(path)
    _check(len(raw_hashes) == 695 and sum(len(record["views"]) for record in records) == 695, "Raw clip registry differs from 695")
    return {
        "actions": 297,
        "matches": 28,
        "clips": 695,
        "cohorts": cohorts,
        "clean_joint_class_support": clean_support,
        "overall_supervised": 282,
        "action_ids_sha256": _canonical_hash(action_ids),
        "action_order": "manifest order retained; numeric IDs parsed only for identity/export",
        "match_disjoint_from_train_validation": True,
        "raw_file_hashes": raw_hashes,
        "raw_file_registry_sha256": _canonical_hash(raw_hashes),
        "test_cache_created": False,
        "test_features_computed": False,
        "test_predictions_computed": False,
        "test_metrics_computed": False,
    }


def _audit_validation_replays(config: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    cache = load_boundary_cache(config["inputs"]["validation_cache"])
    load_and_validate_cache_provenance(cache, "validation")
    _check(cache.sha256 == config["inputs"]["validation_cache_sha256"] and cache.provenance_sha256 == config["inputs"]["validation_provenance_sha256"], "Validation cache/provenance differs")
    records = []
    for expected in config["inputs"]["runs"]:
        key = expected["key"]
        run_dir = Path(expected["run_dir"])
        run_record = _read_json(run_dir / "run.json")
        _check(run_record.get("run_id") == expected["run_id"] and run_record.get("method") == expected["method"] and run_record.get("seed") == expected["seed"], f"{key}: run identity differs")
        _check(run_record.get("best_epoch") == expected["selected_epoch"] and run_record.get("best_checkpoint_restored") is True and run_record.get("test_evaluated") is False, f"{key}: selected checkpoint/scope differs")
        _check(run_record.get("smoke") is False and run_record.get("pipeline_validation_only") is False, f"{key}: smoke run refused")
        saved = _read_saved_predictions(run_dir / "predictions.csv", cache)
        model, metadata = load_boundary_run(run_dir)
        _check(all(parameter.device.type == "cpu" for parameter in model.parameters()) and not model.training, f"{key}: replay is not CPU eval")
        replay = predict_boundary_cache(model, cache, 64)
        error = float(np.max(np.abs(replay - saved)))
        _check(error <= 1e-5 and np.array_equal(replay.argmax(axis=1), saved.argmax(axis=1)), f"{key}: validation replay differs")
        replay_metrics = boundary_metrics(cache, replay)
        _compare_records(_read_json(run_dir / "best_metrics.json"), replay_metrics, tolerance=1e-5, path=f"{key}.best_metrics")
        records.append({"key": key, "run_id": expected["run_id"], "selected_epoch": expected["selected_epoch"], "checkpoint_sha256": expected["checkpoint_sha256"], "max_absolute_probability_error": error, "decisions_exact": True, "validation_replay_only": True})
    return {"runs": records, "test_features_or_predictions_used": False}


def _new_audit_dir(config: dict[str, Any]) -> Path:
    root = Path(config["audit"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-locked-test-audit-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    return output


def audit_locked_test(config_path: str | Path) -> tuple[Path, bool]:
    config = load_locked_test_config(config_path)
    output = _new_audit_dir(config)
    source = _implementation_source(config)
    environment = _environment_record()
    recipe = _extraction_recipe(config)
    audit: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "config_path": config["config_path"],
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "environment_sha256": environment["environment_sha256"],
        "input_hashes": {},
        "input_hashes_sha256": None,
        "raw_file_registry_sha256": None,
        "extraction_recipe": recipe,
        "extraction_recipe_sha256": _canonical_hash(recipe),
        "test_outcomes_computed": False,
        "test_cache_created": False,
        "test_features_computed": False,
        "test_predictions_computed": False,
        "test_metrics_computed": False,
        "validation_replay_performed": False,
        "failures": [],
    }
    audit_source: dict[str, Any] = {"format_version": 1, "status": "INVALID", "implementation": source, "test_metadata": None, "validation_replays": None, "test_outcomes_computed": False}
    try:
        registry = _preflight_inputs(config)
        audit["input_hashes"] = registry
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        metadata = _audit_test_metadata(config)
        audit["raw_file_registry_sha256"] = metadata["raw_file_registry_sha256"]
        audit_source["test_metadata"] = metadata
        audit_source["validation_replays"] = _audit_validation_replays(config, registry)
        audit["validation_replay_performed"] = True
        for name, record in registry.items():
            _check(_sha256(record["path"]) == record["sha256"], f"Input changed during audit: {name}")
        audit["status"] = "passed"
        audit_source["status"] = "passed"
    except Exception as error:
        audit["failures"] = [f"{type(error).__name__}: {error}"]
        audit_source["status"] = "INVALID"
        audit_source["failure"] = audit["failures"][0]
    audit["completed_at"] = _timestamp()
    _write_json(output / "audit_source.json", audit_source)
    _write_json(output / "environment.json", environment)
    _write_json(output / "audit.json", audit)
    _write_artifact_manifest(output)
    return output, audit["status"] == "passed"


def _decision(delta: float, lower: float, upper: float) -> str:
    if delta < 0.0 and upper < 0.0:
        return "ACCEPT"
    if delta > 0.0 and lower > 0.0:
        return "REJECT"
    return "INCONCLUSIVE"


def _cluster_indices(matches: np.ndarray, rows: np.ndarray, rng: np.random.Generator, replicates: int) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.asarray(sorted(set(matches[rows].tolist())), dtype=str)
    return ordered, rng.integers(0, len(ordered), size=(replicates, len(ordered)))


def _nll_bootstrap(candidate: np.ndarray, soft: np.ndarray, cache: BoundaryCache, rng: np.random.Generator, replicates: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = _cohort_mask(cache, "severity_2") & cache["supervision_mask"]
    candidates = cache["joint_candidate_mask"][rows]
    matches = cache["match_ids"][rows].astype(str)
    ordered, draws = _cluster_indices(matches, np.ones(len(matches), dtype=bool), rng, replicates)
    match_rows = {match: np.flatnonzero(matches == match) for match in ordered.tolist()}
    counts = np.asarray([len(match_rows[match]) for match in ordered], dtype=np.int64)

    def values(probabilities: np.ndarray) -> tuple[np.ndarray, float]:
        mass = np.clip(np.sum(probabilities[rows] * candidates, axis=1, dtype=np.float64), 1e-12, 1.0)
        nll = -np.log(mass)
        return np.asarray([float(nll[match_rows[match]].sum(dtype=np.float64)) for match in ordered], dtype=np.float64), float(nll.mean(dtype=np.float64))

    candidate_sums, candidate_observed = values(candidate)
    soft_sums, soft_observed = values(soft)
    observed = candidate_observed - soft_observed
    deltas = np.empty(replicates, dtype=np.float64)
    export = []
    for replicate, draw in enumerate(draws):
        multiplicity = np.bincount(draw, minlength=len(ordered)).astype(np.float64)
        support = float(multiplicity @ counts)
        candidate_value = float(multiplicity @ candidate_sums) / support
        soft_value = float(multiplicity @ soft_sums) / support
        delta = candidate_value - soft_value
        deltas[replicate] = delta
        export.append({"replicate": replicate, "candidate_ensemble_nll": candidate_value, "soft_ensemble_nll": soft_value, "delta": delta, "sampled_match_ids": json.dumps(ordered[draw].tolist(), ensure_ascii=False, separators=(",", ":"))})
    _check(np.isfinite(deltas).all(), "H1 bootstrap contains non-finite values")
    lower, upper = np.quantile(deltas, [0.0125, 0.9875], method="linear")
    return {"delta": observed, "lower": float(lower), "upper": float(upper), "decision": _decision(observed, float(lower), float(upper)), "candidate_ensemble_nll": candidate_observed, "soft_ensemble_nll": soft_observed, "valid_replicates": replicates, "ordered_matches": ordered.tolist(), "draw_shape": [replicates, len(ordered)]}, export


def _aurc_bootstrap(individual: list[np.ndarray], ensemble: np.ndarray, cache: BoundaryCache, rng: np.random.Generator, replicates: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = _cohort_mask(cache, "clean")
    labels = cache["joint_labels"][rows]
    action_ids = np.asarray([int(value) for value in cache["action_ids"][rows]], dtype=np.int64)
    matches = cache["match_ids"][rows].astype(str)
    ordered, draws = _cluster_indices(matches, np.ones(len(matches), dtype=bool), rng, replicates)
    match_rows = {match: np.flatnonzero(matches == match) for match in ordered.tolist()}
    errors = [(probabilities[rows].argmax(axis=1) != labels).astype(np.float64) for probabilities in individual]
    confidence = [probabilities[rows].max(axis=1) for probabilities in individual]
    ensemble_error = (ensemble[rows].argmax(axis=1) != labels).astype(np.float64)
    ensemble_confidence = ensemble[rows].max(axis=1)
    individual_observed = [float(tie_group_risk_coverage(error, conf, action_ids)["aurc"]) for error, conf in zip(errors, confidence, strict=True)]
    mean_observed = float(np.mean(individual_observed, dtype=np.float64))
    ensemble_observed = float(tie_group_risk_coverage(ensemble_error, ensemble_confidence, action_ids)["aurc"])
    observed = ensemble_observed - mean_observed
    deltas = np.empty(replicates, dtype=np.float64)
    export = []
    for replicate, draw in enumerate(draws):
        sampled = np.concatenate([match_rows[ordered[index]] for index in draw])
        aurcs = [float(tie_group_risk_coverage(error[sampled], conf[sampled], action_ids[sampled])["aurc"]) for error, conf in zip(errors, confidence, strict=True)]
        ensemble_aurc = float(tie_group_risk_coverage(ensemble_error[sampled], ensemble_confidence[sampled], action_ids[sampled])["aurc"])
        mean_aurc = float(np.mean(aurcs, dtype=np.float64))
        delta = ensemble_aurc - mean_aurc
        deltas[replicate] = delta
        export.append({"replicate": replicate, "seed_42_aurc": aurcs[0], "seed_43_aurc": aurcs[1], "seed_44_aurc": aurcs[2], "mean_individual_aurc": mean_aurc, "candidate_ensemble_aurc": ensemble_aurc, "delta": delta, "sampled_match_ids": json.dumps(ordered[draw].tolist(), ensure_ascii=False, separators=(",", ":"))})
    _check(np.isfinite(deltas).all(), "H2 bootstrap contains non-finite values")
    lower, upper = np.quantile(deltas, [0.0125, 0.9875], method="linear")
    return {"delta": observed, "lower": float(lower), "upper": float(upper), "decision": _decision(observed, float(lower), float(upper)), "candidate_ensemble_aurc": ensemble_observed, "individual_aurcs": individual_observed, "mean_individual_aurc": mean_observed, "valid_replicates": replicates, "ordered_matches": ordered.tolist(), "draw_shape": [replicates, len(ordered)]}, export


def _load_frozen_probabilities(cache: BoundaryCache, prediction_dir: Path) -> dict[str, np.ndarray]:
    probabilities = {key: _read_saved_predictions(prediction_dir / f"{key}.csv", cache) for key in RUN_KEYS}
    for keys, ensemble in ((CANDIDATE_KEYS, "candidate_ensemble"), (SOFT_KEYS, "soft_ensemble")):
        probabilities[ensemble] = np.mean(np.stack([probabilities[key] for key in keys], axis=0), axis=0, dtype=np.float64)
    return probabilities


def _write_analysis(cache: BoundaryCache, prediction_dir: Path, output_dir: Path, provenance: dict[str, Any], replicates: int = 10000) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=False)
    probabilities = _load_frozen_probabilities(cache, prediction_dir)
    methods = [*RUN_KEYS, "candidate_ensemble", "soft_ensemble"]
    public = []
    metric_rows = []
    confusion_rows = []
    calibration_rows = []
    risk_rows = []
    for method in methods:
        values = probabilities[method]
        _write_predictions(output_dir / f"{method}.csv", cache, values)
        metrics = boundary_metrics(cache, values)
        quality = _clean_probability_quality(cache, values)
        clean = _cohort_mask(cache, "clean")
        errors = (values[clean].argmax(axis=1) != cache["joint_labels"][clean]).astype(np.float64)
        confidence = values[clean].max(axis=1)
        action_ids = np.asarray([int(value) for value in cache["action_ids"][clean]], dtype=np.int64)
        curve = tie_group_risk_coverage(errors, confidence, action_ids)
        for index, point in enumerate(curve["points"]):
            risk_rows.append({"method": method, "point_index": index, **point, "aurc": curve["aurc"]})
        public.append({"method": method, "metrics": metrics, "clean_probability_quality": quality, "clean_joint_error_aurc": curve["aurc"]})
        flattened = []
        _flatten_metrics("", metrics, flattened)
        _flatten_metrics("clean_probability_quality", quality, flattened)
        metric_rows.extend({"method": method, **row} for row in flattened)
        calibration_rows.extend({"method": method, **row} for row in quality["bins"])
        run_like = {"arm": method, "seed": None, "metrics": metrics}
        confusion_rows.extend(_confusion_rows(run_like))
    rng = np.random.default_rng(20261220)
    h1, h1_rows = _nll_bootstrap(probabilities["candidate_ensemble"], probabilities["soft_ensemble"], cache, rng, replicates)
    h2, h2_rows = _aurc_bootstrap([probabilities[key] for key in CANDIDATE_KEYS], probabilities["candidate_ensemble"], cache, rng, replicates)
    _check(h1["valid_replicates"] == h2["valid_replicates"] == replicates, "Incomplete bootstrap")
    absolute = {}
    for method in methods:
        metrics = next(item["metrics"] for item in public if item["method"] == method)
        absolute[method] = {
            "no_offence_recall": _nested(metrics, "clean", "joint", "per_class_recall", "No Offence"),
            "red_recall": _nested(metrics, "clean", "joint", "per_class_recall", "Offence - Red"),
            "no_offence_support": 22,
            "red_support": 5,
            "absolute_inadequacy": _nested(metrics, "clean", "joint", "per_class_recall", "No Offence") == 0.0 or _nested(metrics, "clean", "joint", "per_class_recall", "Offence - Red") == 0.0,
        }
    report = {
        "format_version": 1,
        "experiment_id": "boundaryvar-locked-test",
        "status": "completed",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output_dir),
        "test_outcomes_computed": True,
        "methods": public,
        "H1": {"definition": "candidate ensemble minus soft ensemble severity-2 candidate NLL", "support": 30, "matches": 16, "interval": "97.5% Bonferroni linear percentile", **h1},
        "H2": {"definition": "candidate ensemble clean joint-error AURC minus arithmetic mean of three individual candidate AURCs", "support": 248, "matches": 28, "interval": "97.5% Bonferroni linear percentile", **h2},
        "absolute_recall_headlines": absolute,
        "provenance": provenance,
        "claim_limits": "Frozen locked-test methodological evidence only; no reviewer benefit, promotion, deployment, or additional tuning",
    }
    report["completed_at"] = _timestamp()
    _write_json(output_dir / "locked_test_report.json", report)
    _write_csv(output_dir / "metrics.csv", ["method", "metric", "value"], metric_rows)
    _write_csv(output_dir / "confusion_matrices.csv", ["arm", "seed", "kind", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output_dir / "calibration_bins.csv", ["method", "bin", "lower", "upper", "support", "mean_confidence", "accuracy", "absolute_gap"], calibration_rows)
    _write_csv(output_dir / "risk_coverage.csv", ["method", "point_index", "coverage", "risk", "selected_count", "cumulative_errors", "confidence", "aurc"], risk_rows)
    h1_export = [{"hypothesis": "H1", **row} for row in h1_rows]
    h2_export = [{"hypothesis": "H2", **row} for row in h2_rows]
    _write_csv(output_dir / "primary_bootstrap.csv", ["hypothesis", "replicate", "candidate_ensemble_nll", "soft_ensemble_nll", "seed_42_aurc", "seed_43_aurc", "seed_44_aurc", "mean_individual_aurc", "candidate_ensemble_aurc", "delta", "sampled_match_ids"], h1_export + h2_export)
    with (output_dir / "report.md").open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR locked-test evaluation\n\n")
        handle.write("One sealed evaluation of frozen methods. No reviewer-benefit, promotion, deployment, or additional tuning claim.\n\n")
        handle.write(f"H1 delta: `{h1['delta']!r}`, 97.5% interval `[{h1['lower']!r}, {h1['upper']!r}]`: **{h1['decision']}**.\n\n")
        handle.write(f"H2 delta: `{h2['delta']!r}`, 97.5% interval `[{h2['lower']!r}, {h2['upper']!r}]`: **{h2['decision']}**.\n\n")
        handle.write("Absolute NoOffence recall is reported over 22 actions and Red recall over 5. Zero values are absolute inadequacies regardless of hypothesis decisions.\n")
    _write_artifact_manifest(output_dir)
    return report


def _normalized_locked_report(report: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(report)
    for key in ("created_at", "completed_at", "output_dir"):
        normalized.pop(key, None)
    return normalized


def _deterministic_recompute(cache: BoundaryCache, prediction_dir: Path, first_dir: Path, second_dir: Path) -> None:
    first = _read_json(first_dir / "locked_test_report.json")
    second = _write_analysis(cache, prediction_dir, second_dir, first["provenance"], replicates=10000)
    for name in ("metrics.csv", "confusion_matrices.csv", "calibration_bins.csv", "risk_coverage.csv", "primary_bootstrap.csv", "report.md"):
        _check((first_dir / name).read_bytes() == (second_dir / name).read_bytes(), f"Deterministic recomputation differs: {name}")
    _check(_normalized_locked_report(first) == _normalized_locked_report(second), "Deterministic report JSON recomputation differs")


def _verify_audit(config: dict[str, Any], audit_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(audit_dir).expanduser().resolve()
    _check(path.is_dir(), f"Audit directory does not exist: {path}")
    audit = _read_json(path / "audit.json")
    _verify_artifact_manifest(path)
    _check(audit.get("status") == "passed" and audit.get("test_outcomes_computed") is False, "A passed pre-test audit is required")
    _check(audit.get("test_cache_created") is False and audit.get("test_features_computed") is False and audit.get("test_predictions_computed") is False and audit.get("test_metrics_computed") is False, "Audit contains forbidden test computation")
    for key in ("config_file_sha256", "canonical_config_sha256"):
        _check(audit.get(key) == config[key], f"Audit {key} differs")
    source = _implementation_source(config)
    _check(audit.get("implementation_source_sha256") == source["source_sha256"], "Implementation changed after audit")
    environment = _environment_record()
    _check(audit.get("environment_sha256") == environment["environment_sha256"], "Environment differs from audit")
    registry = _preflight_inputs(config)
    _check(audit.get("input_hashes") == registry and audit.get("input_hashes_sha256") == _canonical_hash(registry), "Inputs differ from audit")
    metadata = _audit_test_metadata(config)
    _check(metadata["raw_file_registry_sha256"] == audit.get("raw_file_registry_sha256"), "Raw file registry changed")
    recipe = _extraction_recipe(config)
    _check(audit.get("extraction_recipe") == recipe and audit.get("extraction_recipe_sha256") == _canonical_hash(recipe), "Extraction recipe changed")
    bindings = {
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "input_hashes_sha256": audit["input_hashes_sha256"],
        "environment_sha256": audit["environment_sha256"],
        "raw_file_registry_sha256": audit["raw_file_registry_sha256"],
        "extraction_recipe_sha256": audit["extraction_recipe_sha256"],
        "audit_json_sha256": _sha256(path / "audit.json"),
        "audit_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json"),
    }
    return path, audit, bindings


def _verify_smoke(config: dict[str, Any], audit_path: Path, audit_bindings: dict[str, str], smoke_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(smoke_dir).expanduser().resolve()
    _check(path.is_dir() and path != audit_path and path not in audit_path.parents, "Smoke must be separate from audit")
    smoke = _read_json(path / "smoke.json")
    _verify_artifact_manifest(path)
    _check(smoke.get("status") == "passed" and smoke.get("pipeline_validation_only") is True and smoke.get("non_test_synthetic") is True, "A passed non-test synthetic smoke is required")
    _check(smoke.get("test_outcomes_computed") is False and smoke.get("test_inputs_used") is False and smoke.get("test_cache_created") is False, "Smoke contains forbidden test state")
    for key, expected in audit_bindings.items():
        _check(smoke.get(key) == expected, f"Smoke binding differs: {key}")
    return path, smoke, {"smoke_json_sha256": _sha256(path / "smoke.json"), "smoke_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json")}


def _verify_approval(config: dict[str, Any], audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path) -> dict[str, Any]:
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    smoke_path, smoke, smoke_bindings = _verify_smoke(config, audit_path, bindings, smoke_dir)
    bindings.update(smoke_bindings)
    approval_file = Path(approval_path).expanduser().resolve()
    _check(approval_file.is_file(), "Independent approval JSON is required")
    approval = _read_json(approval_file)
    _check(approval_file.parent not in {audit_path, smoke_path} and audit_path not in approval_file.parents and smoke_path not in approval_file.parents, "Approval must be outside audit and smoke directories")
    _check({"status", "reviewer", "test_outcomes_computed", *bindings} <= set(approval), "Approval lacks required bindings")
    _check(approval["status"] == "approved" and isinstance(approval["reviewer"], str) and bool(approval["reviewer"].strip()), "Approval status/reviewer is invalid")
    _check(approval["test_outcomes_computed"] is False, "Approval must bind test_outcomes_computed=false")
    for key, expected in bindings.items():
        _check(approval[key] == expected, f"Approval binding mismatch: {key}")
    _check(approval.get("evaluation_completed") is not True, "Completed approval receipt refuses another evaluation")
    return {"audit_path": audit_path, "audit": audit, "smoke_path": smoke_path, "smoke": smoke, "approval_path": approval_file, "approval": approval, "approval_sha256": _sha256(approval_file), "bindings": bindings}


def _assert_evaluation_available(output_dir: Path, approval: dict[str, Any]) -> None:
    _check(not output_dir.exists(), f"Evaluation output must be new; completed/existing output refuses evaluate: {output_dir}")
    _check(approval["approval"].get("evaluation_completed") is not True, "Completed approval receipt refuses evaluate")


def evaluate_locked_test(config_path: str | Path, audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path, output_dir: str | Path) -> Path:
    config = load_locked_test_config(config_path)
    approval = _verify_approval(config, audit_dir, smoke_dir, approval_path)
    output = Path(output_dir).expanduser().resolve()
    _assert_evaluation_available(output, approval)
    _check(approval["audit_path"] not in output.parents and approval["smoke_path"] not in output.parents, "Evaluation output must be separate from audit/smoke")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.staging-{new_run_id()}"
    _check(not staging.exists(), "Staging output already exists")
    staging.mkdir(parents=False, exist_ok=False)
    try:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        extraction = load_config(config["inputs"]["extraction_config"])
        extraction["data"]["root"] = str(Path(config["inputs"]["test_root"]).parent)
        extraction["model"]["view_chunk_size"] = 4
        extraction["video"]["num_frames"] = 16
        extraction["video"]["frame_size"] = 224
        cache_features(extraction, config["inputs"]["test_manifest"], staging / "features", batch_size=2, device="cpu")
        cache = load_boundary_cache(staging / "features" / "test.npz")
        load_and_validate_cache_provenance(cache, "test")
        _check(cache["embeddings"].shape == (297, 4, 768) and cache["embeddings"].dtype == np.float32, "Test cache shape/dtype differs")
        _check(cache.provenance.get("evaluation_performed") is False and cache.provenance_complete and not cache.smoke_cache, "Test cache provenance/evaluation lock failed")
        _check(_audit_test_metadata(config)["raw_file_registry_sha256"] == approval["audit"]["raw_file_registry_sha256"], "Raw files changed during evaluation")
        predictions = staging / "predictions"
        predictions.mkdir()
        prediction_hashes = {}
        for expected in config["inputs"]["runs"]:
            key = expected["key"]
            model, metadata = load_boundary_run(expected["run_dir"])
            _check(all(parameter.device.type == "cpu" for parameter in model.parameters()) and not model.training, f"{key}: inference is not CPU eval")
            probabilities = predict_boundary_cache(model, cache, 64)
            _write_predictions(predictions / f"{key}.csv", cache, probabilities)
            prediction_hashes[key] = _sha256(predictions / f"{key}.csv")
        provenance = {
            "config_file_sha256": config["config_file_sha256"],
            "canonical_config_sha256": config["canonical_config_sha256"],
            "implementation_source_sha256": _implementation_source(config)["source_sha256"],
            "input_hashes_sha256": approval["audit"]["input_hashes_sha256"],
            "raw_file_registry_sha256": approval["audit"]["raw_file_registry_sha256"],
            "extraction_recipe_sha256": approval["audit"]["extraction_recipe_sha256"],
            "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
            "cache": {"path": str(cache.path), "sha256": cache.sha256, "provenance_path": str(cache.provenance_path), "provenance_sha256": cache.provenance_sha256, "shape": [297, 4, 768], "dtype": "float32", "evaluation_performed": False},
            "individual_prediction_sha256": prediction_hashes,
            "feature_invocations": 1,
            "model_invocations_per_checkpoint": 1,
        }
        analysis = _write_analysis(cache, predictions, staging / "analysis", provenance)
        _deterministic_recompute(cache, predictions, staging / "analysis", staging / "recompute")
        receipt = {
            "format_version": 1,
            "status": "completed",
            "evaluation_completed": True,
            "test_outcomes_computed": True,
            "created_at": _timestamp(),
            "output_dir": str(output),
            "approval_sha256": approval["approval_sha256"],
            "analysis_json_sha256": _sha256(staging / "analysis" / "locked_test_report.json"),
            "deterministic_recomputation": "passed",
            "feature_invocations": 1,
            "model_invocations_per_checkpoint": 1,
        }
        _write_json(staging / "evaluation_receipt.json", receipt)
        _write_json(staging / "environment.json", _environment_record())
        _write_json(staging / "approval_receipt.json", approval["approval"])
        _write_artifact_manifest(staging)
        _check(not output.exists(), "Evaluation output appeared during staging; refusing overwrite")
        os.replace(staging, output)
    except Exception:
        raise
    return output


def verify_locked_test(config_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    config = load_locked_test_config(config_path)
    output = Path(output_dir).expanduser().resolve()
    _check(output.is_dir(), f"Sealed evaluation output does not exist: {output}")
    manifest = _verify_artifact_manifest(output)
    receipt = _read_json(output / "evaluation_receipt.json")
    _check(receipt.get("status") == "completed" and receipt.get("evaluation_completed") is True and receipt.get("test_outcomes_computed") is True, "Evaluation receipt is incomplete")
    _check(receipt.get("deterministic_recomputation") == "passed" and receipt.get("feature_invocations") == 1 and receipt.get("model_invocations_per_checkpoint") == 1, "Evaluation one-shot receipt is invalid")
    return {
        "status": "verified_hash_only",
        "output_dir": str(output),
        "artifact_manifest_sha256": _sha256(output / "artifact_manifest.json"),
        "evaluation_receipt_sha256": _sha256(output / "evaluation_receipt.json"),
        "files_verified": len(manifest["files"]),
        "cache_model_metric_bootstrap_rerun": False,
    }


def _synthetic_cache() -> BoundaryCache:
    cohort_specs = [
        ("clean", 248, 582),
        ("severity_2", 30, 68),
        ("severity_4", 4, 10),
        ("between", 15, 35),
    ]
    records = []
    clean_labels = [0] * 22 + [1] * 153 + [2] * 68 + [3] * 5
    clean_position = 0
    for cohort, actions, clips in cohort_specs:
        remaining_views = clips - 2 * actions
        for index in range(actions):
            view_count = 3 if index < remaining_views else 2
            if cohort == "clean":
                label = clean_labels[clean_position]
                clean_position += 1
                candidates = [label]
                historical = min(label, 2)
            elif cohort == "severity_2":
                label, candidates, historical = -1, [1, 2], -1
            elif cohort == "severity_4":
                label, candidates, historical = -1, [2, 3], -1
            else:
                label, candidates, historical = -1, None, -1
            match_modulus = {"clean": 28, "severity_2": 16, "severity_4": 4, "between": 12}[cohort]
            match_index = index % match_modulus
            records.append({"cohort": cohort, "joint_label": label, "candidates": candidates, "historical": historical, "match": f"synthetic-match-{match_index:02d}", "views": view_count})
    cohort_names = np.asarray(sorted({record["cohort"] for record in records}), dtype=np.str_)
    arrays = {
        "action_ids": np.asarray([str(1000 + 3 * index) for index in range(len(records))], dtype=np.str_),
        "match_ids": np.asarray([record["match"] for record in records], dtype=np.str_),
        "embeddings": np.zeros((len(records), 4, 768), dtype=np.float32),
        "view_mask": np.zeros((len(records), 4), dtype=np.bool_),
        "view_ids": np.full((len(records), 4), "", dtype="<U6"),
        "joint_candidate_mask": np.zeros((len(records), 4), dtype=np.bool_),
        "joint_labels": np.asarray([record["joint_label"] for record in records], dtype=np.int64),
        "historical_labels": np.asarray([record["historical"] for record in records], dtype=np.int64),
        "supervision_mask": np.asarray([record["cohort"] != "between" for record in records], dtype=np.bool_),
        "cohort_codes": np.asarray([list(cohort_names).index(record["cohort"]) for record in records], dtype=np.int64),
        "cohort_names": cohort_names,
        "cache_id": np.asarray("0" * 64),
    }
    for index, record in enumerate(records):
        arrays["view_mask"][index, : record["views"]] = True
        arrays["view_ids"][index, : record["views"]] = [f"clip_{slot}" for slot in range(record["views"])]
        if record["candidates"] is not None:
            arrays["joint_candidate_mask"][index, record["candidates"]] = True
    _check(arrays["view_mask"].sum() == 695 and len(records) == 297, "Synthetic cache support differs")
    for cohort, expected_matches in (("clean", 28), ("severity_2", 16), ("severity_4", 4), ("between", 12)):
        observed = len({record["match"] for record in records if record["cohort"] == cohort})
        _check(observed == expected_matches, f"Synthetic {cohort} match support differs: {observed}")
    _check(len({record["match"] for record in records}) == 28, "Synthetic total match support differs from 28")
    return BoundaryCache(Path("synthetic-non-test.npz"), "synthetic", arrays)


def smoke_locked_test(config_path: str | Path, audit_dir: str | Path) -> tuple[Path, bool]:
    config = load_locked_test_config(config_path)
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    root = Path(config["smoke"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-locked-test-smoke-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    smoke: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "pipeline_validation_only": True,
        "non_test_synthetic": True,
        "test_inputs_used": False,
        "test_cache_created": False,
        "test_features_computed": False,
        "test_predictions_computed": False,
        "test_metrics_computed": False,
        "test_outcomes_computed": False,
        "audit_dir": str(audit_path),
        **bindings,
        "fixtures": {},
        "failures": [],
    }
    try:
        cache = _synthetic_cache()
        predictions = output / "synthetic-predictions"
        predictions.mkdir()
        for index, key in enumerate(RUN_KEYS):
            torch.manual_seed(9000 + index)
            model = BoundaryVARModel()
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.offence_head.bias.copy_(torch.tensor([0.01 * index, 0.1 + 0.01 * index]))
                model.sanction_head.bias.copy_(torch.tensor([0.1, 0.2, -0.1]))
            if index == 0:
                save_boundary_checkpoint(model, output / "synthetic-roundtrip.safetensors")
                load_boundary_checkpoint(model, output / "synthetic-roundtrip.safetensors")
            probabilities = predict_boundary_cache(model, cache, 64)
            _write_predictions(predictions / f"{key}.csv", cache, probabilities)
        provenance = {"synthetic_only": True, "test_inputs_used": False, "implementation_source_sha256": _implementation_source(config)["source_sha256"]}
        sealed = output / "sealed"
        sealed.mkdir()
        analysis = _write_analysis(cache, predictions, sealed / "analysis", provenance)
        _deterministic_recompute(cache, predictions, sealed / "analysis", sealed / "recompute")
        _check(analysis["H1"]["valid_replicates"] == analysis["H2"]["valid_replicates"] == 10000, "Synthetic bootstrap incomplete")
        _check(len(analysis["H1"]["ordered_matches"]) == 16 and analysis["H1"]["draw_shape"] == [10000, 16], "Synthetic H1 match/draw shape differs from 10000x16")
        _check(len(analysis["H2"]["ordered_matches"]) == 28 and analysis["H2"]["draw_shape"] == [10000, 28], "Synthetic H2 match/draw shape differs from 10000x28")
        _check(all(isinstance(value, (int, float, bool, str, list, dict, type(None))) for value in analysis["absolute_recall_headlines"].values()), "Synthetic report schema failed")
        receipt = {"status": "completed", "evaluation_completed": True, "deterministic_recomputation": "passed", "synthetic_only": True}
        _write_json(sealed / "evaluation_receipt.json", receipt)
        _write_artifact_manifest(sealed)
        final = output / "completed-evaluation"
        os.replace(sealed, final)
        refused = False
        try:
            _assert_evaluation_available(final, {"approval": {"evaluation_completed": True}})
        except DirectJointError:
            refused = True
        _check(refused, "Completed output/receipt did not refuse another evaluation")
        _verify_artifact_manifest(final)
        smoke["fixtures"] = {
            "cache_schema_297x4x768": True,
            "masked_inference_and_save_reload": True,
            "six_prediction_freeze_then_ensembles": True,
            "complete_tie_aurc": True,
            "ordered_single_rng_bootstrap_10000_each": True,
            "cohort_match_support_and_draw_shapes": True,
            "nested_artifact_manifests": True,
            "one_shot_atomic_receipt_and_refusal": True,
            "deterministic_report_recompute": True,
            "synthetic_ids_and_predictions_only": True,
        }
        smoke["status"] = "passed"
    except Exception as error:
        smoke["failures"] = [f"{type(error).__name__}: {error}"]
    smoke["completed_at"] = _timestamp()
    _write_json(output / "smoke_source.json", {"implementation": _implementation_source(config), "pipeline_validation_only": True, "test_outcomes_computed": False})
    _write_json(output / "environment.json", _environment_record())
    _write_json(output / "smoke.json", smoke)
    _write_artifact_manifest(output)
    return output, smoke["status"] == "passed"

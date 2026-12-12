from __future__ import annotations

import csv
import hashlib
import json
import math
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .boundary_training import (
    BoundaryCache,
    boundary_metrics,
    load_and_validate_cache_provenance,
    load_boundary_cache,
    load_boundary_run,
    predict_boundary_cache,
)
from .objectives import JOINT_LABELS
from .runtime import environment_info, new_run_id, source_provenance
from .threshold_reporting import classification_metrics


PROTOCOL_CANONICAL_SHA256 = "a340b3d71fba15aba7836f3b4847e678874cd48071410b3cf15b18370a431b2b"
SEEDS = (42, 43, 44)
EXPECTED_ACTION_IDS = tuple(action_id for action_id in range(411) if action_id != 221)
BINARY_LABELS = ("No Offence", "Offence")
PROBABILITY_COLUMNS = (
    "p_no_offence",
    "p_offence_no_card",
    "p_offence_yellow",
    "p_offence_red",
)
RUN_FILENAMES = (
    "best.safetensors",
    "predictions.csv",
    "best_metrics.json",
    "run.json",
    "resolved_config.yaml",
    "source.json",
    "split_summary.json",
    "training_provenance.json",
    "model_metadata.json",
)
PRE_OUTCOME_ARTIFACTS = ("audit.json", "audit_source.json", "environment.json", "artifact_manifest.json")
SCIENTIFIC_ARTIFACTS = (
    "ensemble_review.json",
    "report.md",
    "predictions.csv",
    "metrics.csv",
    "confusion_matrices.csv",
    "risk_coverage.csv",
    "primary_bootstrap.csv",
    "replay_source.json",
    "environment.json",
    "artifact_manifest.json",
)
EXPECTED_SUPPORT = {
    "all": {"actions": 410, "matches": 45},
    "clean": {
        "actions": 325,
        "matches": 45,
        "no_offence_actions": 34,
        "offence_actions": 291,
        "joint_class_support": [34, 184, 104, 3],
    },
    "severity_2": {"actions": 62, "matches": 35, "candidate_set": [1, 2]},
    "severity_4": {"actions": 8, "matches": 7, "candidate_set": [2, 3]},
    "overall_supervised": {"actions": 395, "cohorts": ["clean", "severity_2", "severity_4"]},
    "between": {"actions": 15, "matches": 12, "role": "excluded descriptive-only; no correctness or selective-risk outcome"},
}


class ReviewError(ValueError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ReviewError(message)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _nested(record: Any, *keys: str) -> Any:
    value = record
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _reject_json_constant(value: str) -> None:
    raise ReviewError(f"Non-finite JSON number is forbidden: {value}")


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required JSON record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle, parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReviewError(f"Unreadable JSON record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required YAML record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise ReviewError(f"Unreadable YAML record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({column: "" if row.get(column) is None else row.get(column) for column in columns} for row in rows)


def load_ensemble_review_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical_sha256 = _canonical_hash(config)
    _check(
        canonical_sha256 == PROTOCOL_CANONICAL_SHA256,
        "The immutable ensemble-review protocol differs from the pre-registered configuration",
    )
    _check(config["experiment"]["id"] == "boundaryvar-ensemble-review", "Unexpected experiment ID")
    _check(config["experiment"]["status"] == "pre_registered", "The protocol must remain pre-registered")
    _check(config["audit"]["seeds"] == list(SEEDS), "The frozen seeds changed")
    _check(config["audit"]["source_method"] == "candidate", "Only candidate source runs are eligible")
    _check(config["audit"]["source_pooling"] == "max", "Only max-pooling source runs are eligible")
    _check(config["audit"]["require_completed_non_smoke_runs"] is True, "Completed non-smoke runs are required")
    _check(config["audit"]["require_test_evaluated_false"] is True, "The source test lock must remain enabled")
    _check(config["audit"]["require_shared_cache_split_and_controlled_provenance"] is True, "Controlled provenance is required")
    _check(config["audit"]["expected_support"] == EXPECTED_SUPPORT, "Expected validation supports changed")
    reproduction = config["audit"]["reproduction"]
    _check(reproduction["device"] == "CPU only; deterministic eval mode, batch size 64, source model and cache preprocessing unchanged", "Replay must remain CPU-only with batch size 64")
    _check(float(reproduction["saved_prediction_max_absolute_error_tolerance"]) == 1e-5, "The amended CPU replay tolerance must remain 1e-5")
    for key in ("saved_candidate_nll_max_absolute_error_tolerance", "saved_metric_recomputation_tolerance"):
        _check(float(reproduction[key]) == 1e-12, f"{key} must remain 1e-12")
    for key in ("replayed_candidate_nll_max_absolute_error_tolerance", "replayed_out_of_set_probability_mass_max_absolute_error_tolerance", "replayed_metric_recomputation_tolerance"):
        _check(float(reproduction[key]) == 1e-5, f"{key} must remain 1e-5")
    _check(reproduction["replayed_out_of_set_error_policy"] == "Exact discrete agreement; zero mismatches tolerated", "Replay decisions must match exactly")
    _check(config["ensemble"]["members"] == list(SEEDS), "Ensemble members changed")
    _check(config["ensemble"]["weights"] == "equal arithmetic weight 1/3 per member", "Ensemble weights changed")
    _check(config["selective_prediction"]["primary_cohort"] == "clean", "Primary cohort changed")
    _check(config["selective_prediction"]["secondary_cohorts"] == ["severity_2", "severity_4"], "Secondary cohorts changed")
    bootstrap = config["bootstrap"]
    _check(bootstrap["seed"] == 20261215 and bootstrap["resamples"] == 10000, "Bootstrap seed or replicate count changed")
    _check(bootstrap["interval"] == 0.95 and bootstrap["quantiles"] == [0.025, 0.975], "Bootstrap interval changed")
    _check(config["decision"]["secondary_override"] is False, "Secondary outcomes cannot override the primary decision")
    for key in ("test_unlocked", "calibration_unlocked", "deployment_claim"):
        _check(config["decision"][key] is False, f"decision.{key} must remain false")
    _check(config["decision"]["promotion"] == "Never; this is validation-only methodological evidence regardless of outcome", "Promotion lock changed")
    _check(config["reporting"]["output_root"] == "../../artifacts/ensemble-review", "Output root changed")
    _check(config["reporting"]["pre_outcome_artifacts"] == list(PRE_OUTCOME_ARTIFACTS), "Pre-outcome artifact registry changed")
    _check(config["reporting"]["scientific_artifacts"] == list(SCIENTIFIC_ARTIFACTS), "Scientific artifact registry changed")
    runs = config["inputs"]["runs"]
    _check(isinstance(runs, list) and [run.get("seed") for run in runs] == list(SEEDS), "Exactly three explicitly ordered runs are required")
    _check(len({run.get("run_id") for run in runs}) == len(SEEDS), "Duplicate source run IDs")
    for run in runs:
        _check(isinstance(run.get("run_id"), str) and run["run_id"], "Every source run requires an explicit run_id")
        _check(isinstance(run.get("run_dir"), str) and run["run_dir"], "Every source run requires an explicit run_dir")
        _check(isinstance(run.get("selected_epoch"), int) and not isinstance(run["selected_epoch"], bool) and run["selected_epoch"] >= 1, "Invalid selected epoch")
        _check(set(run.get("sha256", {})) == set(RUN_FILENAMES), f"seed={run['seed']}: incomplete input hash registry")
        _check(all(_is_sha256(value) for value in run["sha256"].values()), f"seed={run['seed']}: invalid input hash")
    for key in ("study_manifest_sha256", "validation_cache_sha256"):
        _check(_is_sha256(config["inputs"].get(key)), f"Invalid {key}")

    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_config_sha256"] = canonical_sha256
    config["inputs"]["study_manifest"] = str((config_path.parent / config["inputs"]["study_manifest"]).resolve())
    config["inputs"]["validation_cache"] = str((config_path.parent / config["inputs"]["validation_cache"]).resolve())
    for run in config["inputs"]["runs"]:
        run["run_dir"] = str((config_path.parent / run["run_dir"]).resolve())
    config["reporting"]["output_root"] = str((config_path.parent / config["reporting"]["output_root"]).resolve())
    return config


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    registry: dict[str, Any] = {}
    for name, path_key, hash_key in (
        ("study_manifest", "study_manifest", "study_manifest_sha256"),
        ("validation_cache", "validation_cache", "validation_cache_sha256"),
    ):
        path = Path(config["inputs"][path_key])
        _check(path.is_file(), f"Required input is missing: {path}")
        observed = _sha256(path)
        _check(observed == config["inputs"][hash_key], f"SHA256 mismatch for {name}")
        registry[name] = {"path": str(path), "sha256": observed}
    for expected in config["inputs"]["runs"]:
        seed = expected["seed"]
        run_path = Path(expected["run_dir"])
        _check(run_path.is_dir() and run_path.name == expected["run_id"], f"seed={seed}: invalid explicit run directory")
        hashes = {}
        for filename in RUN_FILENAMES:
            path = run_path / filename
            _check(path.is_file(), f"seed={seed}: required input is missing: {filename}")
            observed = _sha256(path)
            _check(observed == expected["sha256"][filename], f"seed={seed}: SHA256 mismatch for {filename}")
            hashes[filename] = observed
        registry[expected["run_id"]] = {"path": str(run_path), "sha256": hashes}
    return registry


def _controlled_config(resolved: dict[str, Any]) -> dict[str, Any]:
    controlled = deepcopy(resolved)
    controlled.pop("config_path", None)
    controlled["training"]["seed"] = None
    controlled["training"]["output_dir"] = None
    return controlled


def _load_audited_runs(config: dict[str, Any], registry: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    study_path = Path(config["inputs"]["study_manifest"])
    study = _read_json(study_path)
    _check(study.get("status") == "completed" and bool(study.get("completed_at")), "Source study is incomplete")
    _check(study.get("test_evaluated") is False, "Source study must explicitly record test_evaluated=false")
    _check(study.get("smoke") is False and study.get("pipeline_validation_only") is False, "Smoke source study is refused")
    _check(_nested(study, "source", "code_revision") == config["audit"]["source_code_revision"], "Study code revision differs from frozen provenance")
    _check(_nested(study, "config", "sha256") == config["audit"]["source_config_sha256"], "Study config hash differs from frozen provenance")
    entries = study.get("runs")
    _check(isinstance(entries, list), "Source study has no explicit run list")
    selected = [entry for entry in entries if isinstance(entry, dict) and entry.get("method") == "candidate" and entry.get("pooling") == "max"]
    _check(len(selected) == 3, "Study must contain exactly three candidate/max runs")
    by_seed = {entry.get("seed"): entry for entry in selected}
    _check(set(by_seed) == set(SEEDS), "Candidate/max study seeds differ from the frozen seeds")
    loaded = []
    for expected in config["inputs"]["runs"]:
        seed, run_id = expected["seed"], expected["run_id"]
        label = f"seed={seed}"
        entry = by_seed[seed]
        run_path = Path(expected["run_dir"])
        _check(entry.get("run_id") == run_id, f"{label}: run ID differs between config and study")
        manifest_dir = entry.get("run_dir")
        _check(isinstance(manifest_dir, str) and manifest_dir, f"{label}: study run directory is missing")
        _check(Path(manifest_dir).parts[-3:] == run_path.parts[-3:], f"{label}: explicit run path identity differs from study")
        _check(entry.get("status") == "completed" and entry.get("error") is None and bool(entry.get("completed_at")), f"{label}: source run is incomplete")
        _check(entry.get("smoke") is False and entry.get("pipeline_validation_only") is False, f"{label}: smoke source run is refused")
        flags = entry.get("smoke_flags")
        _check(isinstance(flags, dict) and flags.get("explicit_smoke") is False, f"{label}: invalid smoke flags")
        _check(all(flags.get(key) is None for key in ("limit", "epochs_override", "batch_size_override", "learning_rate_override")), f"{label}: scientific override recorded")
        record = _read_json(run_path / "run.json")
        resolved = _read_yaml(run_path / "resolved_config.yaml")
        source = _read_json(run_path / "source.json")
        split = _read_json(run_path / "split_summary.json")
        training = _read_json(run_path / "training_provenance.json")
        best = _read_json(run_path / "best_metrics.json")
        metadata = _read_json(run_path / "model_metadata.json")
        _check(record.get("run_id") == run_id, f"{label}: run.json run_id mismatch")
        _check(record.get("experiment") == "boundaryvar-candidate", f"{label}: unexpected source experiment")
        _check(record.get("method") == resolved.get("method") == metadata.get("method") == "candidate", f"{label}: method records disagree")
        _check(record.get("pooling") == _nested(resolved, "model", "pooling") == metadata.get("pooling") == "max", f"{label}: pooling records disagree")
        _check(record.get("seed") == _nested(resolved, "training", "seed") == seed, f"{label}: seed records disagree")
        _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and not record.get("smoke_reasons"), f"{label}: run.json marks smoke")
        _check(record.get("test_evaluated") is False, f"{label}: test_evaluated must be false")
        _check(_nested(resolved, "training", "smoke") is False and split.get("smoke") is False and split.get("limit") is None, f"{label}: smoke/limited config is refused")
        _check(record.get("best_epoch") == entry.get("best_epoch") == expected["selected_epoch"], f"{label}: selected epoch differs across frozen records")
        _check(record.get("best_checkpoint") == "best.safetensors" and record.get("best_checkpoint_restored") is True, f"{label}: selected best checkpoint was not restored")
        _check(metadata.get("checkpoint") == "best.safetensors" and metadata.get("checkpoint_format") == "safetensors", f"{label}: unexpected checkpoint metadata")
        _check(metadata.get("architecture") == "BoundaryVARModel" and metadata.get("joint_classes") == JOINT_LABELS, f"{label}: unexpected model metadata")
        _check(metadata.get("selection") == "raw validation severity-2 joint candidate NLL", f"{label}: unexpected checkpoint selection rule")
        _check(_nested(resolved, "training", "batch_size") == 64, f"{label}: source batch size differs from 64")
        _check(split.get("train_provenance_complete") is True and split.get("validation_provenance_complete") is True, f"{label}: incomplete cache provenance")
        _check(split.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration was used for training/selection")
        _check(split.get("fit_match_overlap_with_calibration") == [] and split.get("training_seed_independent") is True, f"{label}: invalid split provenance")
        _check(record.get("split_summary") == split, f"{label}: split summary differs from run.json")
        _check(record.get("training_provenance") == training == entry.get("training_provenance"), f"{label}: training provenance records differ")
        _check(training.get("batch_size") == 64 and training.get("batch_order_epochs") == record.get("final_epoch") == 30, f"{label}: invalid training budget provenance")
        _check(training.get("additional_rng_consumption") is False, f"{label}: unexpected RNG consumption")
        _check(_is_sha256(training.get("initial_parameter_sha256")) and _is_sha256(training.get("batch_order_fingerprint")), f"{label}: training fingerprints are missing")
        for key in ("source_config", "config_sha256", "code_revision"):
            _check(source.get(key) == _nested(record, "source", key), f"{label}: source provenance mismatch for {key}")
        _check(source.get("code_revision") == config["audit"]["source_code_revision"], f"{label}: source code revision differs")
        _check(source.get("config_sha256") == config["audit"]["source_config_sha256"], f"{label}: source config hash differs")
        source_files = source.get("source_files_sha256")
        _check(isinstance(source_files, dict) and source_files and all(_is_sha256(value) for value in source_files.values()), f"{label}: source file hashes are incomplete")
        caches = record.get("caches")
        _check(isinstance(caches, dict) and entry.get("cache_provenance") == caches, f"{label}: cache provenance differs from study")
        for split_name in ("train", "validation"):
            cache = caches.get(split_name)
            _check(isinstance(cache, dict) and cache == source.get(f"{split_name}_cache"), f"{label}: {split_name} cache records differ")
            _check(cache.get("sha256") == _nested(study, "caches", split_name, "sha256"), f"{label}: {split_name} cache differs from study")
            _check(_is_sha256(cache.get("sha256")) and cache.get("complete") is True and cache.get("partial") is False and cache.get("smoke_cache") is False, f"{label}: invalid {split_name} cache")
        _check(caches["validation"]["sha256"] == config["inputs"]["validation_cache_sha256"], f"{label}: frozen validation cache differs")
        _check(record.get("metrics", {}).get("best") == best, f"{label}: embedded best metrics differ from best_metrics.json")
        _check(_nested(best, "selection", "metric") == "validation_severity_2_joint_candidate_nll" and _nested(best, "selection", "direction") == "minimize" and _nested(best, "selection", "calibrated") is False, f"{label}: invalid selection record")
        loaded.append({
            "seed": seed,
            "run_id": run_id,
            "run_dir": str(run_path),
            "selected_epoch": expected["selected_epoch"],
            "record": record,
            "resolved": resolved,
            "controlled_config": _controlled_config(resolved),
            "source": source,
            "split": split,
            "caches": caches,
            "training": training,
            "best": best,
            "metadata": metadata,
            "input_hashes": registry[run_id]["sha256"],
        })
    reference = loaded[0]
    for run in loaded[1:]:
        label = f"seed={run['seed']}"
        _check(run["controlled_config"] == reference["controlled_config"], f"{label}: controlled config differs")
        _check(run["split"] == reference["split"], f"{label}: split/support provenance differs")
        _check(run["caches"] == reference["caches"], f"{label}: cache provenance differs")
        _check(run["source"].get("source_files_sha256") == reference["source"].get("source_files_sha256"), f"{label}: controlled source hashes differ")
    study_record = {
        "study_id": study.get("study_id"),
        "path": str(study_path),
        "sha256": registry["study_manifest"]["sha256"],
        "code_revision": _nested(study, "source", "code_revision"),
        "config_sha256": _nested(study, "config", "sha256"),
        "status": "completed",
        "test_evaluated": False,
        "smoke": False,
    }
    return study_record, loaded


def _strings(values: np.ndarray) -> list[str]:
    return [str(value) for value in values.tolist()]


def _cohort_names(cache: BoundaryCache) -> list[str]:
    return _strings(cache["cohort_names"])


def _cohort_mask(cache: BoundaryCache, name: str, order: np.ndarray | None = None) -> np.ndarray:
    names = _cohort_names(cache)
    if name not in names:
        return np.zeros(len(cache) if order is None else len(order), dtype=np.bool_)
    codes = cache["cohort_codes"] if order is None else cache["cohort_codes"][order]
    return codes == names.index(name)


def _cache_order(cache: BoundaryCache) -> np.ndarray:
    try:
        action_ids = np.asarray([int(value) for value in cache["action_ids"]], dtype=np.int64)
    except (TypeError, ValueError) as error:
        raise ReviewError("Validation cache action_id values must be numeric integers") from error
    _check(len(set(action_ids.tolist())) == len(action_ids), "Validation cache contains duplicate numeric action_id values")
    order = np.argsort(action_ids, kind="stable")
    _check(tuple(action_ids[order].tolist()) == EXPECTED_ACTION_IDS, "Validation cache action IDs differ from 0 through 410 excluding 221")
    return order


def _load_validation_cache(config: dict[str, Any]) -> BoundaryCache:
    cache = load_boundary_cache(config["inputs"]["validation_cache"])
    load_and_validate_cache_provenance(cache, "validation")
    _check(cache.sha256 == config["inputs"]["validation_cache_sha256"], "Validation cache changed during loading")
    _check(cache.provenance_complete and not cache.smoke_cache, "Validation cache is partial, smoke, or incompletely documented")
    _check(cache.provenance.get("evaluation_performed") is False, "Validation cache provenance does not establish feature-only extraction")
    _cache_order(cache)
    return cache


def _validate_supports(cache: BoundaryCache, order: np.ndarray) -> dict[str, Any]:
    names = _cohort_names(cache)
    _check(set(names) == {"clean", "severity_2", "severity_4", "between"}, "Validation cache cohort names differ")
    match_ids = cache["match_ids"][order].astype(np.str_)
    joint_labels = cache["joint_labels"][order]
    candidates = cache["joint_candidate_mask"][order]
    supervision = cache["supervision_mask"][order]
    observed: dict[str, Any] = {}
    for cohort in ("clean", "severity_2", "severity_4", "between"):
        rows = _cohort_mask(cache, cohort, order)
        observed[cohort] = {"actions": int(rows.sum()), "matches": len(set(match_ids[rows].tolist()))}
    observed["all"] = {"actions": len(order), "matches": len(set(match_ids.tolist()))}
    clean = _cohort_mask(cache, "clean", order)
    severity_2 = _cohort_mask(cache, "severity_2", order)
    severity_4 = _cohort_mask(cache, "severity_4", order)
    between = _cohort_mask(cache, "between", order)
    observed["clean"].update({
        "no_offence_actions": int(np.sum(joint_labels[clean] == 0)),
        "offence_actions": int(np.sum(joint_labels[clean] > 0)),
        "joint_class_support": [int(np.sum(joint_labels[clean] == index)) for index in range(4)],
    })
    observed["severity_2"]["candidate_set"] = sorted(set(np.flatnonzero(candidates[severity_2][0]).tolist())) if severity_2.any() else []
    observed["severity_4"]["candidate_set"] = sorted(set(np.flatnonzero(candidates[severity_4][0]).tolist())) if severity_4.any() else []
    overall = supervision & ~between & candidates.any(axis=1)
    observed["overall_supervised"] = {"actions": int(overall.sum()), "cohorts": ["clean", "severity_2", "severity_4"]}
    observed["between"]["role"] = EXPECTED_SUPPORT["between"]["role"]
    _check(observed == EXPECTED_SUPPORT, f"Validation support mismatch: {observed}")
    _check(np.all(candidates[severity_2] == np.asarray([False, True, True, False])), "Severity-2 candidate masks differ")
    _check(np.all(candidates[severity_4] == np.asarray([False, False, True, True])), "Severity-4 candidate masks differ")
    _check(bool(supervision[clean | severity_2 | severity_4].all()) and not bool(supervision[between].any()), "Supervision masks differ by cohort")
    return observed


def _integer_text(value: Any, name: str) -> int:
    _check(isinstance(value, str) and value.strip() != "", f"Missing {name}")
    try:
        return int(value)
    except ValueError as error:
        raise ReviewError(f"{name} must be an integer") from error


def _finite_text(value: Any, name: str) -> float:
    _check(isinstance(value, str) and value.strip() != "", f"Missing {name}")
    try:
        result = float(value)
    except ValueError as error:
        raise ReviewError(f"{name} must be numeric") from error
    _check(math.isfinite(result), f"{name} must be finite")
    return result


def _candidate_observations(cache: BoundaryCache, probabilities: np.ndarray, order: np.ndarray) -> dict[str, np.ndarray]:
    count = len(order)
    candidates = cache["joint_candidate_mask"][order]
    supervision = cache["supervision_mask"][order]
    between = _cohort_mask(cache, "between", order)
    eligible = supervision & ~between & candidates.any(axis=1)
    mass = np.sum(probabilities[eligible] * candidates[eligible], axis=1, dtype=np.float64)
    nll = np.full(count, np.nan, dtype=np.float64)
    out = np.full(count, np.nan, dtype=np.float64)
    out_mass = np.full(count, np.nan, dtype=np.float64)
    nll[eligible] = -np.log(np.clip(mass, 1e-12, 1.0))
    out_mass[eligible] = 1.0 - mass
    predictions = probabilities[eligible].argmax(axis=1)
    out[eligible] = (~candidates[eligible][np.arange(len(predictions)), predictions]).astype(np.float64)
    return {"eligible": eligible, "mass": mass, "nll": nll, "out_of_set_error": out, "out_of_set_probability_mass": out_mass}


def _read_saved_predictions(path: Path, cache: BoundaryCache, order: np.ndarray) -> dict[str, Any]:
    required = {
        "action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label",
        "view_count", "view_ids", *PROBABILITY_COLUMNS, "candidate_set", "candidate_nll",
        "out_of_set_error", "out_of_set_probability_mass",
    }
    by_action: dict[int, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _check(reader.fieldnames is not None and not (required - set(reader.fieldnames)), f"Saved predictions lack required columns: {path}")
        for raw in reader:
            action_id = _integer_text(raw.get("action_id"), "action_id")
            _check(action_id not in by_action, f"Duplicate numeric action_id {action_id} in {path}")
            probabilities = np.asarray([_finite_text(raw.get(column), column) for column in PROBABILITY_COLUMNS], dtype=np.float64)
            _check(((probabilities >= 0.0) & (probabilities <= 1.0)).all(), f"Probability outside [0,1] for action_id={action_id}")
            _check(abs(float(probabilities.sum(dtype=np.float64)) - 1.0) <= 1e-12, f"Probability sum differs from one for action_id={action_id}")
            by_action[action_id] = {"raw": raw, "probabilities": probabilities}
    _check(set(by_action) == set(EXPECTED_ACTION_IDS), f"Saved prediction action IDs differ from 0 through 410 excluding 221: {path}")
    names = _cohort_names(cache)
    probabilities = np.empty((410, 4), dtype=np.float64)
    recorded_nll = np.full(410, np.nan, dtype=np.float64)
    recorded_out = np.full(410, np.nan, dtype=np.float64)
    recorded_mass = np.full(410, np.nan, dtype=np.float64)
    metadata = []
    max_sum_error = 0.0
    for position, cache_index in enumerate(order):
        action_id = int(cache["action_ids"][cache_index])
        row = by_action[action_id]
        raw = row["raw"]
        location = f"{path}: action_id={action_id}"
        cohort = names[int(cache["cohort_codes"][cache_index])]
        valid_views = cache["view_mask"][cache_index]
        candidates = cache["joint_candidate_mask"][cache_index]
        eligible = cohort != "between" and bool(cache["supervision_mask"][cache_index]) and bool(candidates.any())
        expected_candidates = ";".join(str(value) for value in np.flatnonzero(candidates)) if eligible else ""
        try:
            view_ids = json.loads(raw["view_ids"])
        except json.JSONDecodeError as error:
            raise ReviewError(f"Invalid view_ids JSON at {location}") from error
        expected_metadata = {
            "match_id": str(cache["match_ids"][cache_index]),
            "cohort": cohort,
            "supervision_mask": bool(cache["supervision_mask"][cache_index]),
            "joint_label": int(cache["joint_labels"][cache_index]),
            "historical_label": int(cache["historical_labels"][cache_index]),
            "view_count": int(valid_views.sum()),
            "view_ids": _strings(cache["view_ids"][cache_index][valid_views]),
            "candidate_set": expected_candidates,
        }
        observed_metadata = {
            "match_id": raw["match_id"],
            "cohort": raw["cohort"],
            "supervision_mask": raw["supervision_mask"],
            "joint_label": _integer_text(raw["joint_label"], "joint_label"),
            "historical_label": _integer_text(raw["historical_label"], "historical_label"),
            "view_count": _integer_text(raw["view_count"], "view_count"),
            "view_ids": view_ids,
            "candidate_set": raw["candidate_set"],
        }
        _check(raw["supervision_mask"] in {"True", "False"}, f"Invalid supervision_mask at {location}")
        observed_metadata["supervision_mask"] = raw["supervision_mask"] == "True"
        _check(observed_metadata == expected_metadata, f"Metadata/cache mismatch at {location}")
        metadata.append({"action_id": action_id, **observed_metadata})
        probabilities[position] = row["probabilities"]
        max_sum_error = max(max_sum_error, abs(float(row["probabilities"].sum(dtype=np.float64)) - 1.0))
        for field, destination in (
            ("candidate_nll", recorded_nll),
            ("out_of_set_error", recorded_out),
            ("out_of_set_probability_mass", recorded_mass),
        ):
            if eligible:
                destination[position] = _finite_text(raw[field], field)
            else:
                _check(raw[field].strip() == "", f"Ineligible row unexpectedly has {field} at {location}")
    return {
        "probabilities": probabilities,
        "candidate_nll": recorded_nll,
        "out_of_set_error": recorded_out,
        "out_of_set_probability_mass": recorded_mass,
        "metadata": metadata,
        "max_probability_sum_error": max_sum_error,
        "path": str(path),
        "sha256": _sha256(path),
    }


def _max_error(left: np.ndarray, right: np.ndarray, rows: np.ndarray | None = None) -> float:
    if rows is not None:
        left, right = left[rows], right[rows]
    if not left.size:
        return 0.0
    _check(np.isfinite(left).all() and np.isfinite(right).all(), "Non-finite value during audit comparison")
    return float(np.max(np.abs(left - right)))


def _compare_records(saved: Any, observed: Any, tolerance: float, path: str = "best_metrics") -> float:
    if isinstance(saved, dict):
        _check(isinstance(observed, dict) and set(saved) == set(observed), f"Metric keys differ at {path}")
        errors = [_compare_records(saved[key], observed[key], tolerance, f"{path}.{key}") for key in saved]
        return max(errors, default=0.0)
    if isinstance(saved, list):
        _check(isinstance(observed, list) and len(saved) == len(observed), f"Metric list differs at {path}")
        errors = [_compare_records(left, right, tolerance, f"{path}[{index}]") for index, (left, right) in enumerate(zip(saved, observed, strict=True))]
        return max(errors, default=0.0)
    if saved is None or isinstance(saved, (str, bool)):
        _check(saved == observed and type(saved) is type(observed), f"Metric value differs at {path}")
        return 0.0
    if isinstance(saved, (int, float)):
        _check(isinstance(observed, (int, float)) and not isinstance(observed, bool), f"Metric is non-numeric at {path}")
        _check(math.isfinite(float(saved)) and math.isfinite(float(observed)), f"Metric is non-finite at {path}")
        error = abs(float(saved) - float(observed))
        _check(error <= tolerance, f"Metric recomputation differs at {path}: {error}")
        return error
    raise ReviewError(f"Unsupported saved metric type at {path}: {type(saved).__name__}")


def _replay_run(run: dict[str, Any], cache: BoundaryCache, order: np.ndarray, saved: dict[str, Any]) -> dict[str, Any]:
    checkpoint = Path(run["run_dir"]) / "best.safetensors"
    _check(_sha256(checkpoint) == run["input_hashes"]["best.safetensors"], f"seed={run['seed']}: checkpoint changed before replay")
    model, metadata = load_boundary_run(run["run_dir"])
    _check(metadata == run["metadata"], f"seed={run['seed']}: model metadata changed during loading")
    _check(all(parameter.device.type == "cpu" for parameter in model.parameters()) and not model.training, f"seed={run['seed']}: replay is not CPU eval mode")
    replay_original = predict_boundary_cache(model, cache, 64)
    replayed = np.asarray(replay_original[order], dtype=np.float64)
    saved_probabilities = saved["probabilities"]
    _check(replayed.shape == saved_probabilities.shape == (410, 4), "Replay probability shape mismatch")
    probability_error = _max_error(saved_probabilities, replayed)
    saved_observations = _candidate_observations(cache, saved_probabilities, order)
    replay_observations = _candidate_observations(cache, replayed, order)
    eligible = saved_observations["eligible"]
    recorded_nll_error = _max_error(saved["candidate_nll"], saved_observations["nll"], eligible)
    replay_nll_error = _max_error(saved["candidate_nll"], replay_observations["nll"], eligible)
    recorded_out_error = _max_error(saved["out_of_set_error"], saved_observations["out_of_set_error"], eligible)
    recorded_mass_error = _max_error(saved["out_of_set_probability_mass"], saved_observations["out_of_set_probability_mass"], eligible)
    replay_out_error = _max_error(saved_observations["out_of_set_error"], replay_observations["out_of_set_error"], eligible)
    replay_mass_error = _max_error(saved_observations["out_of_set_probability_mass"], replay_observations["out_of_set_probability_mass"], eligible)
    tolerance = 1e-12
    replay_tolerance = 1e-5
    _check(probability_error <= replay_tolerance, f"seed={run['seed']}: probability reproduction error {probability_error} exceeds 1e-5")
    for name, error in (
        ("recorded candidate NLL", recorded_nll_error),
        ("recorded out-of-set error", recorded_out_error),
        ("recorded out-of-set mass", recorded_mass_error),
    ):
        _check(error <= tolerance, f"seed={run['seed']}: {name} reproduction error {error} exceeds 1e-12")
    for name, error in (
        ("saved/replayed candidate NLL", replay_nll_error),
        ("saved/replayed out-of-set mass", replay_mass_error),
    ):
        _check(error <= replay_tolerance, f"seed={run['seed']}: {name} reproduction error {error} exceeds 1e-5")
    _check(replay_out_error == 0.0, f"seed={run['seed']}: replay out-of-set decisions differ")
    replay_metrics = boundary_metrics(cache, replay_original)
    replay_metric_error = _compare_records(run["best"], replay_metrics, replay_tolerance)
    saved_original = np.empty_like(replay_original)
    saved_original[order] = saved_probabilities
    saved_metrics = boundary_metrics(cache, saved_original)
    saved_metric_error = _compare_records(run["best"], saved_metrics, tolerance)
    return {
        "status": "passed",
        "device": "cpu",
        "eval_mode": True,
        "batch_size": 64,
        "checkpoint": "best.safetensors",
        "selected_epoch": run["selected_epoch"],
        "saved_parsed_tolerance": tolerance,
        "saved_replay_continuous_tolerance": replay_tolerance,
        "replay_out_of_set_error_policy": "exact",
        "max_absolute_saved_replay_probability_error": probability_error,
        "max_absolute_recorded_saved_candidate_nll_error": recorded_nll_error,
        "max_absolute_saved_replay_candidate_nll_error": replay_nll_error,
        "max_absolute_recorded_out_of_set_error": recorded_out_error,
        "max_absolute_recorded_out_of_set_mass_error": recorded_mass_error,
        "max_absolute_saved_replay_out_of_set_error": replay_out_error,
        "max_absolute_saved_replay_out_of_set_mass_error": replay_mass_error,
        "max_absolute_saved_best_metric_replay_recomputation_error": replay_metric_error,
        "max_absolute_saved_best_metric_saved_probability_recomputation_error": saved_metric_error,
        "all_saved_metrics_and_matrices_recomputed": True,
        "scientific_use_of_replay_probabilities": False,
    }


def _implementation_source(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package_dir = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package_dir / "boundary_training.py",
        package_dir / "boundary_model.py",
        package_dir / "objectives.py",
        package_dir / "threshold_reporting.py",
        package_dir / "runtime.py",
        package_dir.parents[1] / "experiments" / "run_ensemble_review.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


def _write_artifact_manifest(output_dir: Path) -> Path:
    path = output_dir / "artifact_manifest.json"
    files = sorted(item for item in output_dir.iterdir() if item.is_file() and item != path)
    _write_json(path, {"format_version": 1, "files": {item.name: _sha256(item) for item in files}})
    return path


def _new_output_dir(config: dict[str, Any], audit: bool) -> Path:
    root = Path(config["reporting"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    stage = "-audit" if audit else ""
    output_dir = root / f"{config['experiment']['id']}{stage}-{new_run_id()}"
    output_dir.mkdir(parents=False, exist_ok=False)
    return output_dir


def _base_audit(config: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    return {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output_dir),
        "config_path": config["config_path"],
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "input_hashes": {},
        "input_hashes_sha256": None,
        "scope": {
            "validation_only": True,
            "test_evaluated": False,
            "test_unlocked": False,
            "calibration_unlocked": False,
            "promotion": False,
            "deployment_claim": False,
        },
        "outcomes_computed": False,
        "ensemble_probabilities_computed": False,
        "ensemble_metrics_computed": False,
        "risk_curves_computed": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "decision": {"status": "INVALID", "reason": "Audit has not passed; no hypothesis conclusion is available"},
        "failures": [],
    }


def _write_audit_outputs(output_dir: Path, audit: dict[str, Any], audit_source: dict[str, Any], source: dict[str, Any]) -> None:
    _write_json(output_dir / "audit_source.json", audit_source)
    _write_json(output_dir / "environment.json", environment_info())
    audit["implementation_source_sha256"] = source["source_sha256"]
    audit["completed_at"] = _timestamp()
    _write_json(output_dir / "audit.json", audit)
    _write_artifact_manifest(output_dir)


def audit_ensemble_review(config_path: str | Path) -> tuple[Path, bool]:
    config = load_ensemble_review_config(config_path)
    output_dir = _new_output_dir(config, audit=True)
    source = _implementation_source(config)
    audit = _base_audit(config, output_dir)
    audit_source: dict[str, Any] = {
        "format_version": 1,
        "status": "INVALID",
        "study": None,
        "runs": [],
        "validation_cache": None,
        "implementation": source,
        "scientific_probability_source": "Three hash-pinned saved predictions.csv files, parsed as float64; replay probabilities are audit-only",
        "outcomes_computed": False,
    }
    try:
        registry = _preflight_inputs(config)
        audit["input_hashes"] = registry
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        study, runs = _load_audited_runs(config, registry)
        cache = _load_validation_cache(config)
        order = _cache_order(cache)
        supports = _validate_supports(cache, order)
        provenance_path = cache.provenance_path
        _check(provenance_path is not None and cache.provenance_sha256 is not None, "Validation cache sidecar is missing")
        registry["validation_cache_provenance"] = {"path": str(provenance_path), "sha256": cache.provenance_sha256}
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        saved_runs = []
        reference_metadata = None
        for run in runs:
            saved = _read_saved_predictions(Path(run["run_dir"]) / "predictions.csv", cache, order)
            _check(saved["sha256"] == run["input_hashes"]["predictions.csv"], f"seed={run['seed']}: predictions changed during audit")
            if reference_metadata is None:
                reference_metadata = saved["metadata"]
            else:
                _check(saved["metadata"] == reference_metadata, f"seed={run['seed']}: cross-run metadata mismatch")
            reproduction = _replay_run(run, cache, order, saved)
            saved_runs.append({
                "seed": run["seed"],
                "run_id": run["run_id"],
                "run_dir": run["run_dir"],
                "selected_epoch": run["selected_epoch"],
                "method": "candidate",
                "pooling": "max",
                "status": "completed",
                "smoke": False,
                "test_evaluated": False,
                "input_hashes": run["input_hashes"],
                "source": run["source"],
                "controlled_config_sha256": _canonical_hash(run["controlled_config"]),
                "split_sha256": _canonical_hash(run["split"]),
                "saved_prediction_alignment": "independently sorted by numeric action_id; exact cache and cross-run metadata match",
                "max_saved_probability_sum_error": saved["max_probability_sum_error"],
                "reproduction": reproduction,
            })
        for run, saved_run in zip(runs, saved_runs, strict=True):
            validation_record = run["caches"]["validation"]
            _check(validation_record["sidecar"]["sha256"] == cache.provenance_sha256, f"seed={run['seed']}: cache sidecar hash differs")
            _check(validation_record["cache_id"] == str(cache["cache_id"].reshape(-1)[0]), f"seed={run['seed']}: cache ID differs")
            _check(validation_record["actions"] == len(cache), f"seed={run['seed']}: cache support differs")
        for name, path, expected in (
            ("study manifest", Path(config["inputs"]["study_manifest"]), config["inputs"]["study_manifest_sha256"]),
            ("validation cache", cache.path, config["inputs"]["validation_cache_sha256"]),
        ):
            _check(_sha256(path) == expected, f"{name} changed during audit")
        for run in runs:
            for filename, expected in run["input_hashes"].items():
                _check(_sha256(Path(run["run_dir"]) / filename) == expected, f"seed={run['seed']}: {filename} changed during audit")
        audit_source.update({
            "status": "passed",
            "study": study,
            "runs": saved_runs,
            "validation_cache": {
                "path": str(cache.path),
                "sha256": cache.sha256,
                "cache_id": str(cache["cache_id"].reshape(-1)[0]),
                "sidecar": {"path": str(provenance_path), "sha256": cache.provenance_sha256},
                "supports": supports,
                "action_order": "numeric action_id 0 through 410 excluding 221",
                "exact_identity_fields": ["action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label", "candidate_mask", "view_mask", "view_ids"],
            },
        })
        audit.update({
            "status": "passed",
            "input_hashes": registry,
            "input_hashes_sha256": _canonical_hash(registry),
            "checks": {
                "all_declared_input_hashes_match": True,
                "completed_non_smoke_candidate_max_runs": True,
                "seeds": list(SEEDS),
                "selected_epochs": {str(run["seed"]): run["selected_epoch"] for run in runs},
                "test_evaluated_false_at_study_and_runs": True,
                "shared_cache_split_controlled_provenance": True,
                "independent_numeric_action_alignment": True,
                "exact_metadata_and_cache_identity": True,
                "probability_domain_sums_and_supports": True,
                "cpu_eval_batch_64_checkpoint_replay": True,
                "saved_candidate_nll_reproduced": True,
                "all_saved_metrics_and_matrices_recomputed": True,
            },
            "decision": {"status": "AUDIT_PASSED", "reason": "Eligible for independent pre-outcome review; no ensemble outcome has been computed"},
            "approval_requirements": {
                "status": "approved",
                "reviewer": "non-empty independent reviewer identifier",
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
                "audit_json_sha256": "SHA256 of this audit.json",
                "audit_artifact_manifest_sha256": "SHA256 of this audit artifact_manifest.json",
                "input_hashes_sha256": audit["input_hashes_sha256"],
            },
        })
    except Exception as error:
        audit["status"] = "INVALID"
        audit["failures"] = [f"{type(error).__name__}: {error}"]
        audit["decision"] = {"status": "INVALID", "reason": "Audit failed; no performance result or hypothesis interpretation is available"}
        audit_source["status"] = "INVALID"
        audit_source["failure"] = audit["failures"][0]
    _write_audit_outputs(output_dir, audit, audit_source, source)
    return output_dir, audit["status"] == "passed"


def _verify_current_inputs(registry: dict[str, Any]) -> None:
    for name, record in registry.items():
        if name == "validation_cache_provenance" or name in {"study_manifest", "validation_cache"}:
            _check(Path(record["path"]).is_file(), f"Audited input is missing: {name}")
            _check(_sha256(record["path"]) == record["sha256"], f"Audited input changed: {name}")
        else:
            run_path = Path(record["path"])
            _check(run_path.is_dir(), f"Audited run directory is missing: {name}")
            for filename, expected in record["sha256"].items():
                path = run_path / filename
                _check(path.is_file() and _sha256(path) == expected, f"Audited input changed: {name}/{filename}")


def _verify_approval(config: dict[str, Any], audit_dir: str | Path, approval_path: str | Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, str]]:
    audit_path = Path(audit_dir).expanduser().resolve()
    approval_file = Path(approval_path).expanduser().resolve()
    _check(audit_path.is_dir(), f"Explicit audit directory does not exist: {audit_path}")
    _check(approval_file.is_file(), f"Explicit approval JSON does not exist: {approval_file}")
    _check(approval_file.parent != audit_path, "Approval must be a separate record outside the audit directory")
    audit_json_path = audit_path / "audit.json"
    audit_manifest_path = audit_path / "artifact_manifest.json"
    _check(audit_json_path.is_file() and audit_manifest_path.is_file(), "Audit JSON or artifact manifest is missing")
    audit = _read_json(audit_json_path)
    approval = _read_json(approval_file)
    manifest = _read_json(audit_manifest_path)
    _check(audit.get("status") == "passed", "Run refuses an audit that has not passed")
    _check(audit.get("outcomes_computed") is False and audit.get("bootstrap_performed") is False, "Audit contains a forbidden outcome state")
    _check(audit.get("config_file_sha256") == config["config_file_sha256"], "Audit config file hash differs from current config")
    _check(audit.get("canonical_config_sha256") == config["canonical_config_sha256"], "Audit canonical config hash differs from current config")
    expected_files = {"audit.json", "audit_source.json", "environment.json"}
    _check(manifest.get("files") is not None and set(manifest["files"]) == expected_files, "Audit artifact manifest has an unexpected file registry")
    for name, expected in manifest["files"].items():
        _check(_is_sha256(expected) and _sha256(audit_path / name) == expected, f"Audit artifact hash mismatch: {name}")
    registry = audit.get("input_hashes")
    _check(isinstance(registry, dict) and registry, "Audit input hash registry is missing")
    _check(audit.get("input_hashes_sha256") == _canonical_hash(registry), "Audit combined input hash is invalid")
    required_approval = {
        "status",
        "reviewer",
        "config_file_sha256",
        "canonical_config_sha256",
        "audit_json_sha256",
        "audit_artifact_manifest_sha256",
        "input_hashes_sha256",
    }
    _check(required_approval <= set(approval), "Approval record lacks required hash bindings or reviewer")
    _check(approval["status"] == "approved", "Approval status must be approved")
    _check(isinstance(approval["reviewer"], str) and bool(approval["reviewer"].strip()), "Approval reviewer identifier is empty")
    expected_bindings = {
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "audit_json_sha256": _sha256(audit_json_path),
        "audit_artifact_manifest_sha256": _sha256(audit_manifest_path),
        "input_hashes_sha256": audit["input_hashes_sha256"],
    }
    for key, expected in expected_bindings.items():
        _check(approval[key] == expected, f"Approval binding mismatch: {key}")
    _verify_current_inputs(registry)
    return audit_path, audit, approval, expected_bindings


def tie_group_risk_coverage(risks: np.ndarray, confidences: np.ndarray, action_ids: np.ndarray) -> dict[str, Any]:
    risks = np.asarray(risks, dtype=np.float64)
    confidences = np.asarray(confidences, dtype=np.float64)
    try:
        action_ids = np.asarray(action_ids, dtype=np.int64)
    except (TypeError, ValueError) as error:
        raise ReviewError("Risk-coverage action IDs must be numeric integers") from error
    _check(risks.shape == confidences.shape == action_ids.shape and risks.ndim == 1, "Risk, confidence, and action IDs must be matching vectors")
    _check((not risks.size) or (np.isfinite(risks).all() & ((risks == 0.0) | (risks == 1.0)).all()), "Risks must be finite binary values")
    _check((not confidences.size) or np.isfinite(confidences).all(), "Confidences must be finite")
    count = len(risks)
    if not count:
        return {"support": 0, "aurc": None, "points": []}
    order = np.lexsort((np.arange(count), action_ids, -confidences))
    sorted_confidences = confidences[order]
    sorted_risks = risks[order]
    points = [{"coverage": 0.0, "risk": 0.0, "selected_count": 0, "cumulative_errors": 0.0, "confidence": None}]
    start = 0
    cumulative_errors = 0.0
    while start < count:
        end = start + 1
        while end < count and sorted_confidences[end] == sorted_confidences[start]:
            end += 1
        cumulative_errors = float(cumulative_errors + sorted_risks[start:end].sum(dtype=np.float64))
        points.append({
            "coverage": float(end / count),
            "risk": float(cumulative_errors / end),
            "selected_count": int(end),
            "cumulative_errors": cumulative_errors,
            "confidence": float(sorted_confidences[start]),
        })
        start = end
    coverage = np.asarray([point["coverage"] for point in points], dtype=np.float64)
    risk = np.asarray([point["risk"] for point in points], dtype=np.float64)
    aurc = float(np.sum((coverage[1:] - coverage[:-1]) * (risk[1:] + risk[:-1]) / np.float64(2.0), dtype=np.float64))
    _check(points[-1]["coverage"] == 1.0 and points[-1]["selected_count"] == count, "Risk curve does not end at full coverage")
    return {"support": count, "aurc": aurc, "points": points}


def _decisions(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint = probabilities.argmax(axis=1).astype(np.int64)
    binary = (probabilities[:, 1:].sum(axis=1, dtype=np.float64) >= 0.5).astype(np.int64)
    confidence = probabilities.max(axis=1).astype(np.float64, copy=False)
    return joint, binary, confidence


def _finite_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def _method_result(method: str, cache: BoundaryCache, order: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    _check(probabilities.shape == (410, 4) and probabilities.dtype == np.float64, "Scientific probabilities must be a float64 [410,4] array")
    joint, binary, confidence = _decisions(probabilities)
    clean = _cohort_mask(cache, "clean", order)
    clean_labels = cache["joint_labels"][order][clean]
    observations = _candidate_observations(cache, probabilities, order)
    eligible = observations["eligible"]
    metrics: dict[str, Any] = {
        "clean": {
            "support": int(clean.sum()),
            "matches": len(set(_strings(cache["match_ids"][order][clean]))),
            "binary": classification_metrics(clean_labels > 0, binary[clean], BINARY_LABELS),
            "joint": classification_metrics(clean_labels, joint[clean], tuple(JOINT_LABELS)),
            "candidate_nll": _finite_mean(observations["nll"][clean]),
        },
        "overall_supervised": {
            "support": int(eligible.sum()),
            "matches": len(set(_strings(cache["match_ids"][order][eligible]))),
            "candidate_nll": _finite_mean(observations["nll"][eligible]),
        },
    }
    curves: dict[str, Any] = {}
    for cohort in ("clean", "severity_2", "severity_4"):
        rows = _cohort_mask(cache, cohort, order)
        if cohort == "clean":
            risks = (joint[rows] != cache["joint_labels"][order][rows]).astype(np.float64)
        else:
            risks = observations["out_of_set_error"][rows]
            metrics[cohort] = {
                "support": int(rows.sum()),
                "matches": len(set(_strings(cache["match_ids"][order][rows]))),
                "candidate_nll": _finite_mean(observations["nll"][rows]),
                "out_of_set_error": _finite_mean(observations["out_of_set_error"][rows]),
                "out_of_set_probability_mass": _finite_mean(observations["out_of_set_probability_mass"][rows]),
            }
        curves[cohort] = tie_group_risk_coverage(risks, confidence[rows], np.arange(len(order), dtype=np.int64)[rows])
    between = _cohort_mask(cache, "between", order)
    metrics["between"] = {
        "support": int(between.sum()),
        "matches": len(set(_strings(cache["match_ids"][order][between]))),
        "descriptive_mean_probabilities": {label: _finite_mean(probabilities[between, index]) for index, label in enumerate(JOINT_LABELS)},
        "correctness_metrics": None,
        "risk_coverage": None,
        "exclusion": EXPECTED_SUPPORT["between"]["role"],
    }
    return {
        "method": method,
        "probabilities": probabilities,
        "joint": joint,
        "binary": binary,
        "confidence": confidence,
        "observations": observations,
        "metrics": metrics,
        "curves": curves,
    }


def _mean_values(values: list[Any]) -> Any:
    first = values[0]
    if first is None:
        _check(all(value is None for value in values), "Cannot average partially undefined values")
        return None
    if isinstance(first, dict):
        return {key: _mean_values([value[key] for value in values]) for key in first}
    if isinstance(first, list):
        return [_mean_values([value[index] for value in values]) for index in range(len(first))]
    if isinstance(first, str):
        _check(all(value == first for value in values), "Cannot average differing strings")
        return first
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        _check(all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values), "Cannot average non-numeric values")
        return float(np.mean(np.asarray(values, dtype=np.float64), dtype=np.float64))
    raise ReviewError(f"Unsupported mean value type: {type(first).__name__}")


def paired_match_cluster_bootstrap(
    individual_probabilities: list[np.ndarray],
    ensemble_probabilities: np.ndarray,
    joint_labels: np.ndarray,
    match_ids: np.ndarray,
    *,
    resamples: int = 10000,
    seed: int = 20261215,
) -> dict[str, Any]:
    _check(len(individual_probabilities) == 3, "Primary bootstrap requires exactly three individual methods")
    methods = [np.asarray(value, dtype=np.float64) for value in individual_probabilities] + [np.asarray(ensemble_probabilities, dtype=np.float64)]
    joint_labels = np.asarray(joint_labels, dtype=np.int64)
    match_ids = np.asarray(match_ids, dtype=np.str_)
    _check(all(value.shape == (len(joint_labels), 4) for value in methods), "Bootstrap probability shapes differ")
    _check(joint_labels.ndim == 1 and joint_labels.size > 0 and joint_labels.size == len(match_ids), "Bootstrap labels and matches must be non-empty vectors")
    ordered_matches = np.asarray(sorted(set(match_ids.tolist())), dtype=str)
    _check(len(ordered_matches) > 0, "Bootstrap requires at least one match")
    match_rows = {match: np.flatnonzero(match_ids == match) for match in ordered_matches.tolist()}
    errors = []
    confidences = []
    action_ids = np.arange(len(joint_labels), dtype=np.int64)
    for probabilities in methods:
        joint, _, confidence = _decisions(probabilities)
        errors.append((joint != joint_labels).astype(np.float64))
        confidences.append(confidence)
    rng = np.random.default_rng(seed)
    cluster_indices = rng.integers(0, len(ordered_matches), size=(resamples, len(ordered_matches)))
    replicates = []
    for replicate, draw in enumerate(cluster_indices):
        sampled = np.concatenate([match_rows[ordered_matches[index]] for index in draw])
        curves = [tie_group_risk_coverage(error[sampled], confidence[sampled], action_ids[sampled]) for error, confidence in zip(errors, confidences, strict=True)]
        individual_aurcs = [float(curve["aurc"]) for curve in curves[:3]]
        mean_aurc = float(np.mean(np.asarray(individual_aurcs, dtype=np.float64), dtype=np.float64))
        ensemble_aurc = float(curves[3]["aurc"])
        replicates.append({
            "replicate": replicate,
            "seed_42_aurc": individual_aurcs[0],
            "seed_43_aurc": individual_aurcs[1],
            "seed_44_aurc": individual_aurcs[2],
            "mean_individual_aurc": mean_aurc,
            "ensemble_aurc": ensemble_aurc,
            "delta": float(ensemble_aurc - mean_aurc),
            "sampled_match_ids": json.dumps(ordered_matches[draw].tolist(), ensure_ascii=False, separators=(",", ":")),
        })
    deltas = np.asarray([row["delta"] for row in replicates], dtype=np.float64)
    valid = np.isfinite(deltas)
    summary: dict[str, Any] = {
        "seed": seed,
        "resamples": resamples,
        "valid_resamples": int(valid.sum()),
        "ordered_matches": ordered_matches.tolist(),
        "cluster_size": len(ordered_matches),
        "method": "paired validation match-cluster percentile bootstrap with complete tie-group curves recomputed for every method and replicate",
        "quantile_method": "linear",
        "lower_95": None,
        "upper_95": None,
        "status": "computed" if valid.sum() == resamples else "INVALID",
    }
    if valid.sum() == resamples:
        lower, upper = np.quantile(deltas, [0.025, 0.975], method="linear")
        summary.update(lower_95=float(lower), upper_95=float(upper))
    return {"replicates": replicates, "summary": summary}


def _prediction_rows(cache: BoundaryCache, order: np.ndarray, metadata: list[dict[str, Any]], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for index, base in enumerate(metadata):
        row = {
            **base,
            "view_ids": json.dumps(base["view_ids"], ensure_ascii=False, separators=(",", ":")),
        }
        for result in results:
            prefix = result["method"]
            probabilities = result["probabilities"][index]
            for class_index, column in enumerate(PROBABILITY_COLUMNS):
                row[f"{prefix}_{column}"] = float(probabilities[class_index])
            row[f"{prefix}_joint_prediction_index"] = int(result["joint"][index])
            row[f"{prefix}_joint_prediction"] = JOINT_LABELS[result["joint"][index]]
            row[f"{prefix}_binary_prediction_index"] = int(result["binary"][index])
            row[f"{prefix}_binary_prediction"] = BINARY_LABELS[result["binary"][index]]
            row[f"{prefix}_confidence"] = float(result["confidence"][index])
            eligible = bool(result["observations"]["eligible"][index])
            row[f"{prefix}_candidate_nll"] = float(result["observations"]["nll"][index]) if eligible else None
            row[f"{prefix}_out_of_set_probability_mass"] = float(result["observations"]["out_of_set_probability_mass"][index]) if eligible else None
            if base["cohort"] == "clean":
                row[f"{prefix}_joint_error"] = float(result["joint"][index] != base["joint_label"])
                row[f"{prefix}_binary_error"] = float(result["binary"][index] != int(base["joint_label"] > 0))
                row[f"{prefix}_out_of_set_error"] = None
            elif base["cohort"] in {"severity_2", "severity_4"}:
                row[f"{prefix}_joint_error"] = None
                row[f"{prefix}_binary_error"] = None
                row[f"{prefix}_out_of_set_error"] = float(result["observations"]["out_of_set_error"][index])
            else:
                row[f"{prefix}_joint_error"] = None
                row[f"{prefix}_binary_error"] = None
                row[f"{prefix}_out_of_set_error"] = None
        rows.append(row)
    return rows


def _public_method(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "method": result["method"],
        "seed": result.get("seed"),
        "run_id": result.get("run_id"),
        "metrics": result["metrics"],
        "risk_coverage": result["curves"],
    }


def _metric_rows(public_methods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []

    def add(method: dict[str, Any], cohort: str, metric: str, value: Any, class_name: str | None = None) -> None:
        rows.append({"method": method["method"], "seed": method.get("seed"), "run_id": method.get("run_id"), "cohort": cohort, "metric": metric, "class_name": class_name, "value": value})

    for method in public_methods:
        for kind in ("binary", "joint"):
            record = method["metrics"]["clean"][kind]
            for metric in ("support", "accuracy", "balanced_accuracy", "macro_f1"):
                add(method, "clean", f"{kind}_{metric}", record[metric])
            for group, metric in (("per_class_recall", "recall"), ("per_class_f1", "f1"), ("class_support", "support"), ("predicted_class_support", "predicted_support")):
                for label, value in record[group].items():
                    add(method, "clean", f"{kind}_{metric}", value, label)
        add(method, "clean", "candidate_nll", method["metrics"]["clean"]["candidate_nll"])
        for cohort in ("severity_2", "severity_4"):
            for metric, value in method["metrics"][cohort].items():
                add(method, cohort, metric, value)
        for metric, value in method["metrics"]["overall_supervised"].items():
            add(method, "overall_supervised", metric, value)
        for metric in ("support", "matches"):
            add(method, "between", metric, method["metrics"]["between"][metric])
        for label, value in method["metrics"]["between"]["descriptive_mean_probabilities"].items():
            add(method, "between", "descriptive_mean_probability", value, label)
        for cohort, curve in method.get("risk_coverage", {}).items():
            add(method, cohort, "aurc", curve["aurc"])
    return rows


def _confusion_rows(public_methods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for method in public_methods:
        for kind in ("binary", "joint"):
            record = method["metrics"]["clean"][kind]
            for actual_index, actual in enumerate(record["labels"]):
                for predicted_index, predicted in enumerate(record["labels"]):
                    rows.append({
                        "method": method["method"],
                        "seed": method.get("seed"),
                        "run_id": method.get("run_id"),
                        "cohort": "clean",
                        "kind": kind,
                        "actual": actual,
                        "predicted": predicted,
                        "count": record["confusion_matrix"][actual_index][predicted_index],
                    })
    return rows


def _risk_rows(public_methods: list[dict[str, Any]], cache: BoundaryCache, order: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for method in public_methods:
        if method["method"] == "individual_mean":
            continue
        for cohort, curve in method["risk_coverage"].items():
            matches = len(set(_strings(cache["match_ids"][order][_cohort_mask(cache, cohort, order)])))
            for point_index, point in enumerate(curve["points"]):
                rows.append({
                    "method": method["method"],
                    "seed": method.get("seed"),
                    "run_id": method.get("run_id"),
                    "cohort": cohort,
                    "support": curve["support"],
                    "matches": matches,
                    "point_index": point_index,
                    **point,
                    "aurc": curve["aurc"],
                })
    return rows


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return repr(value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _write_report(path: Path, report: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR ensemble review\n\n")
        handle.write("**Validation-only methodological evidence. No promotion, test, calibration, or deployment unlock.**\n\n")
        primary = report["primary"]
        handle.write("## Primary clean joint-error AURC\n\n")
        handle.write("| method | AURC |\n| --- | --- |\n")
        for method in report["methods"]:
            if method["method"] == "individual_mean":
                continue
            handle.write(f"| {method['method']} | {_display(method['risk_coverage']['clean']['aurc'])} |\n")
        handle.write(f"| individual mean | {_display(primary['mean_individual_aurc'])} |\n\n")
        handle.write(f"Ensemble-minus-mean delta: `{_display(primary['delta'])}`. Paired match-cluster 95% percentile interval: `[{_display(primary['bootstrap']['lower_95'])}, {_display(primary['bootstrap']['upper_95'])}]` from {primary['bootstrap']['valid_resamples']} valid replicates.\n\n")
        handle.write(f"Decision: **{report['decision']['status']}**. Secondary outcomes cannot override this primary rule.\n\n")
        handle.write("## Mandatory metrics\n\n")
        handle.write("Complete binary/joint supports, predicted supports, recalls, F1, balanced accuracy, macro F1, and confusion matrices are in metrics.csv and confusion_matrices.csv. Severity-2/4 candidate NLL, out-of-set error/mass, and all tie-group risk-coverage boundaries are exported. Between is descriptive-only and excluded from correctness and selective risk.\n\n")
        descriptive = report["descriptive_probability"]
        handle.write("## Descriptive candidate NLL\n\n")
        handle.write(f"Overall supervised support is {descriptive['support']}. Ensemble NLL is `{_display(descriptive['ensemble_candidate_nll'])}`; equal individual-mean NLL is `{_display(descriptive['mean_individual_candidate_nll'])}`; Jensen gap is `{_display(descriptive['ensemble_minus_mean'])}`. This concavity gap is descriptive and is not a hypothesis test.\n")


def run_ensemble_review(config_path: str | Path, audit_dir: str | Path, approval_path: str | Path) -> list[Path]:
    config = load_ensemble_review_config(config_path)
    audit_path, audit, approval, approval_bindings = _verify_approval(config, audit_dir, approval_path)
    output_dir = _new_output_dir(config, audit=False)
    cache = _load_validation_cache(config)
    order = _cache_order(cache)
    _validate_supports(cache, order)
    saved = []
    reference_metadata = None
    for run in config["inputs"]["runs"]:
        parsed = _read_saved_predictions(Path(run["run_dir"]) / "predictions.csv", cache, order)
        if reference_metadata is None:
            reference_metadata = parsed["metadata"]
        else:
            _check(parsed["metadata"] == reference_metadata, f"seed={run['seed']}: cross-run metadata changed after audit")
        saved.append(parsed)
    individual_probabilities = [np.asarray(item["probabilities"], dtype=np.float64) for item in saved]
    ensemble_probabilities = np.mean(np.stack(individual_probabilities, axis=0), axis=0, dtype=np.float64)
    results = []
    for run, parsed in zip(config["inputs"]["runs"], saved, strict=True):
        result = _method_result(f"seed_{run['seed']}", cache, order, parsed["probabilities"])
        result.update(seed=run["seed"], run_id=run["run_id"])
        results.append(result)
    ensemble = _method_result("ensemble", cache, order, ensemble_probabilities)
    results.append(ensemble)
    individual_mean = {
        "method": "individual_mean",
        "seed": None,
        "run_id": None,
        "metrics": _mean_values([result["metrics"] for result in results[:3]]),
        "curves": {
            cohort: {
                "support": results[0]["curves"][cohort]["support"],
                "aurc": float(np.mean(np.asarray([result["curves"][cohort]["aurc"] for result in results[:3]], dtype=np.float64), dtype=np.float64)),
                "points": None,
            }
            for cohort in ("clean", "severity_2", "severity_4")
        },
    }
    clean = _cohort_mask(cache, "clean", order)
    bootstrap = paired_match_cluster_bootstrap(
        individual_probabilities=[probabilities[clean] for probabilities in individual_probabilities],
        ensemble_probabilities=ensemble_probabilities[clean],
        joint_labels=cache["joint_labels"][order][clean],
        match_ids=cache["match_ids"][order][clean],
        resamples=int(config["bootstrap"]["resamples"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    _check(bootstrap["summary"]["valid_resamples"] == 10000, "Primary bootstrap is incomplete; analysis is INVALID")
    individual_aurcs = [result["curves"]["clean"]["aurc"] for result in results[:3]]
    mean_aurc = float(np.mean(np.asarray(individual_aurcs, dtype=np.float64), dtype=np.float64))
    delta = float(ensemble["curves"]["clean"]["aurc"] - mean_aurc)
    upper = bootstrap["summary"]["upper_95"]
    supported = delta < 0.0 and upper is not None and upper < 0.0
    individual_overall_nll = [result["metrics"]["overall_supervised"]["candidate_nll"] for result in results[:3]]
    mean_nll = float(np.mean(np.asarray(individual_overall_nll, dtype=np.float64), dtype=np.float64))
    ensemble_nll = ensemble["metrics"]["overall_supervised"]["candidate_nll"]
    public_methods = [_public_method(result) for result in results] + [_public_method(individual_mean)]
    source = _implementation_source(config)
    source.update({
        "scientific_probability_source": "Saved float64 predictions.csv probabilities only",
        "run_checkpoint_replay_performed": False,
        "audit_directory": str(audit_path),
        "audit_json_sha256": approval_bindings["audit_json_sha256"],
        "audit_artifact_manifest_sha256": approval_bindings["audit_artifact_manifest_sha256"],
    })
    report = {
        "format_version": 1,
        "experiment": config["experiment"],
        "status": "completed",
        "scope": {
            "validation_only": True,
            "test_evaluated": False,
            "test_unlocked": False,
            "calibration_unlocked": False,
            "promotion": False,
            "deployment_claim": False,
        },
        "provenance": {
            "config_path": config["config_path"],
            "config_file_sha256": config["config_file_sha256"],
            "canonical_config_sha256": config["canonical_config_sha256"],
            "input_hashes": audit["input_hashes"],
            "input_hashes_sha256": audit["input_hashes_sha256"],
            "audit": {"path": str(audit_path), **approval_bindings},
            "approval": {"path": str(Path(approval_path).expanduser().resolve()), "sha256": _sha256(approval_path), "record": approval},
            "implementation_source_sha256": source["source_sha256"],
        },
        "methods": public_methods,
        "primary": {
            "cohort": "clean",
            "risk": "four-class joint 0/1 error",
            "confidence": "maximum raw joint probability",
            "individual_aurcs": {f"seed_{seed}": value for seed, value in zip(SEEDS, individual_aurcs, strict=True)},
            "mean_individual_aurc": mean_aurc,
            "ensemble_aurc": ensemble["curves"]["clean"]["aurc"],
            "delta": delta,
            "delta_definition": "ensemble_aurc - mean(individual_aurcs)",
            "bootstrap": bootstrap["summary"],
        },
        "descriptive_probability": {
            "support": 395,
            "ensemble_candidate_nll": ensemble_nll,
            "mean_individual_candidate_nll": mean_nll,
            "ensemble_minus_mean": float(ensemble_nll - mean_nll),
            "candidate_nll_floor": 1e-12,
            "interpretation": config["metrics"]["descriptive_probability"]["interpretation"],
        },
        "between_exclusions": {
            "support": 15,
            "correctness_metrics": None,
            "risk_coverage": None,
            "role": EXPECTED_SUPPORT["between"]["role"],
        },
        "decision": {
            "status": "hypothesis_supported" if supported else "hypothesis_not_supported",
            "rule": "primary delta strictly below zero and percentile 95% upper bound strictly below zero",
            "secondary_override": False,
            "promotion": False,
            "test_unlocked": False,
            "calibration_unlocked": False,
            "deployment_claim": False,
        },
    }
    prediction_rows = _prediction_rows(cache, order, reference_metadata, results)
    metric_rows = _metric_rows(public_methods)
    confusion_rows = _confusion_rows(public_methods)
    risk_rows = _risk_rows(public_methods, cache, order)
    _write_csv(output_dir / "predictions.csv", list(prediction_rows[0]), prediction_rows)
    _write_csv(output_dir / "metrics.csv", ["method", "seed", "run_id", "cohort", "metric", "class_name", "value"], metric_rows)
    _write_csv(output_dir / "confusion_matrices.csv", ["method", "seed", "run_id", "cohort", "kind", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output_dir / "risk_coverage.csv", ["method", "seed", "run_id", "cohort", "support", "matches", "point_index", "coverage", "risk", "selected_count", "cumulative_errors", "confidence", "aurc"], risk_rows)
    _write_csv(output_dir / "primary_bootstrap.csv", ["replicate", "seed_42_aurc", "seed_43_aurc", "seed_44_aurc", "mean_individual_aurc", "ensemble_aurc", "delta", "sampled_match_ids"], bootstrap["replicates"])
    _write_json(output_dir / "replay_source.json", source)
    _write_json(output_dir / "environment.json", environment_info())
    _write_json(output_dir / "ensemble_review.json", report)
    _write_report(output_dir / "report.md", report)
    manifest = _write_artifact_manifest(output_dir)
    return [output_dir, output_dir / "ensemble_review.json", output_dir / "report.md", output_dir / "predictions.csv", output_dir / "primary_bootstrap.csv", manifest]

from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .objectives import JOINT_LABELS
from .runtime import environment_info, new_run_id, source_provenance
from .threshold_reporting import classification_metrics


PROTOCOL_CANONICAL_SHA256 = "7ce670d3a3078f936f7ed432250bccfe4c58483d930893e7a38848da2cf13d6e"
SEEDS = (42, 43, 44)
METHODS = ("maximum_confidence", "offence_js", "subset_instability")
ALTERNATIVES = ("offence_js", "subset_instability")
PROBABILITY_COLUMNS = (
    "p_no_offence",
    "p_offence_no_card",
    "p_offence_yellow",
    "p_offence_red",
)
ENSEMBLE_FILENAMES = (
    "artifact_manifest.json",
    "confusion_matrices.csv",
    "ensemble_review.json",
    "environment.json",
    "metrics.csv",
    "predictions.csv",
    "primary_bootstrap.csv",
    "replay_source.json",
    "report.md",
    "risk_coverage.csv",
)
CANDIDATE_FILENAMES = (
    "predictions_long.csv.gz",
    "per_action_summary.csv",
    "metrics.json",
    "provenance.json",
    "resolved_analysis_config.yaml",
)
PRE_OUTCOME_ARTIFACTS = ("audit.json", "audit_source.json", "environment.json", "artifact_manifest.json")
SCIENTIFIC_ARTIFACTS = (
    "selective_ranking_review.json",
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
EXPECTED_ACTION_IDS = tuple(action_id for action_id in range(411) if action_id != 221)
EXPECTED_SUPPORT = {
    "clean": {"actions": 325, "matches": 45, "joint_class_support": [34, 184, 104, 3]},
    "severity_2": {"actions": 62, "matches": 35},
    "severity_4": {"actions": 8, "matches": 7},
    "between": {"actions": 15, "matches": 12, "role": "descriptive-only; excluded from all risk curves"},
    "view_count_support": {2: 291, 3: 90, 4: 29},
}
BINARY_LABELS = ("No Offence", "Offence")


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
    _check(bool(rows), f"Cannot write an empty scientific table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({column: "" if row.get(column) is None else row.get(column) for column in columns} for row in rows)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _check(reader.fieldnames is not None, f"CSV header is missing: {path}")
        return list(reader.fieldnames), list(reader)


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


def _bool_text(value: Any, name: str) -> bool:
    _check(value in {"True", "False"}, f"{name} must be True or False")
    return value == "True"


def _probability_vector(raw: dict[str, str], columns: tuple[str, ...], location: str) -> np.ndarray:
    probabilities = np.asarray([_finite_text(raw.get(column), column) for column in columns], dtype=np.float64)
    _check(((probabilities >= 0.0) & (probabilities <= 1.0)).all(), f"Probability outside [0,1] at {location}")
    _check(abs(float(probabilities.sum(dtype=np.float64)) - 1.0) <= 1e-12, f"Probability sum differs from one at {location}")
    return probabilities


def _view_ids_text(value: Any, name: str) -> list[str]:
    try:
        result = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise ReviewError(f"Invalid {name} JSON") from error
    _check(isinstance(result, list) and all(isinstance(item, str) and item for item in result), f"{name} must be a list of nonempty strings")
    _check(len(set(result)) == len(result), f"{name} contains duplicate view IDs")
    return result


def _candidate_set_text(value: Any) -> list[int]:
    _check(isinstance(value, str), "candidate_set must be text")
    if not value:
        return []
    return [_integer_text(item, "candidate_set") for item in value.split(";")]


def load_selective_ranking_review_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical_sha256 = _canonical_hash(config)
    _check(canonical_sha256 == PROTOCOL_CANONICAL_SHA256, "The immutable selective-ranking protocol differs from the pre-registered configuration")
    _check(config["experiment"]["id"] == "boundaryvar-selective-ranking-review", "Unexpected experiment ID")
    _check(config["experiment"]["status"] == "pre_registered" and config["experiment"]["co_primary"] is True, "The co-primary protocol must remain pre-registered")
    _check(config["cohort"]["split"] == "validation" and config["cohort"]["primary"] == "clean", "The primary cohort must remain clean validation")
    _check(config["cohort"]["actions"] == 325 and config["cohort"]["matches"] == 45 and config["cohort"]["all_actions"] == 410, "Cohort support changed")
    _check(config["cohort"]["minimum_valid_views"] == 2 and config["cohort"]["complete_case_filtering"] == "forbidden", "Cohort inclusion rules changed")
    _check(config["cohort"]["expected_support"] == EXPECTED_SUPPORT, "Expected support changed")
    _check(config["scores"]["dtype"] == "float64", "Scores must use float64")
    _check(config["bootstrap"]["seed"] == 20261216 and config["bootstrap"]["replicates"] == 10000, "Bootstrap settings changed")
    _check(config["bootstrap"]["quantiles"] == [0.0125, 0.9875] and config["bootstrap"]["quantile_method"] == "linear", "Bootstrap interval changed")
    _check(config["decision"]["secondary_override"] is False, "Secondary endpoints cannot override co-primary decisions")
    for key in ("test_unlocked", "calibration_unlocked", "promotion", "deployment_claim"):
        _check(config["decision"][key] is False, f"decision.{key} must remain false")
    _check(config["audit"]["device"].startswith("CPU only"), "The study must remain CPU-only")
    _check(config["audit"]["subset_rows_per_run"] == 1938, "Subset row requirement changed")
    _check(float(config["audit"]["full_view_probability_tolerance"]) == 1e-5, "Full-view probability tolerance changed")
    _check(float(config["audit"]["legacy_scalar_tolerance"]) == 1e-12, "Legacy scalar tolerance changed")
    _check(config["reporting"]["output_root"] == "../../artifacts/selective-ranking-review", "Output root changed")
    _check(config["reporting"]["pre_outcome_artifacts"] == list(PRE_OUTCOME_ARTIFACTS), "Pre-outcome artifact registry changed")
    _check(config["reporting"]["scientific_artifacts"] == list(SCIENTIFIC_ARTIFACTS), "Scientific artifact registry changed")
    ensemble = config["inputs"]["ensemble"]
    _check(ensemble["run_id"] == "boundaryvar-ensemble-review-20261212T220712840488Z", "Ensemble source run changed")
    _check(set(ensemble["sha256"]) == set(ENSEMBLE_FILENAMES) and all(_is_sha256(value) for value in ensemble["sha256"].values()), "Ensemble input hashes are incomplete")
    candidates = config["inputs"]["candidates"]
    _check(isinstance(candidates, list) and [run.get("seed") for run in candidates] == list(SEEDS), "Exactly three ordered candidate runs are required")
    for run in candidates:
        _check(isinstance(run.get("run_id"), str) and run["run_id"], "Candidate run_id is missing")
        _check(isinstance(run.get("selected_epoch"), int) and run["selected_epoch"] >= 1, "Candidate selected epoch is invalid")
        _check(_is_sha256(run.get("checkpoint_sha256")), "Candidate checkpoint hash is invalid")
        _check(set(run.get("sha256", {})) == set(CANDIDATE_FILENAMES) and all(_is_sha256(value) for value in run["sha256"].values()), f"seed={run['seed']}: candidate hashes are incomplete")
    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_config_sha256"] = canonical_sha256
    ensemble["run_dir"] = str((config_path.parent / ensemble["run_dir"]).resolve())
    for run in candidates:
        run["run_dir"] = str((config_path.parent / run["run_dir"]).resolve())
    config["reporting"]["output_root"] = str((config_path.parent / config["reporting"]["output_root"]).resolve())
    return config


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    registry: dict[str, Any] = {}
    ensemble = config["inputs"]["ensemble"]
    ensemble_dir = Path(ensemble["run_dir"])
    _check(ensemble_dir.is_dir() and ensemble_dir.name == ensemble["run_id"], "Explicit ensemble directory is invalid")
    for filename, expected in ensemble["sha256"].items():
        path = ensemble_dir / filename
        _check(path.is_file(), f"Missing ensemble input: {filename}")
        observed = _sha256(path)
        _check(observed == expected, f"SHA256 mismatch for ensemble/{filename}")
        registry[f"ensemble/{filename}"] = {"path": str(path), "sha256": observed}
    for run in config["inputs"]["candidates"]:
        run_dir = Path(run["run_dir"])
        _check(run_dir.is_dir() and run_dir.name == f"candidate-seed-{run['seed']}", f"seed={run['seed']}: invalid candidate directory")
        for filename, expected in run["sha256"].items():
            path = run_dir / filename
            _check(path.is_file(), f"seed={run['seed']}: missing input {filename}")
            observed = _sha256(path)
            _check(observed == expected, f"seed={run['seed']}: SHA256 mismatch for {filename}")
            registry[f"seed_{run['seed']}/{filename}"] = {"path": str(path), "sha256": observed}
    return registry


def _validate_support(data: dict[str, Any]) -> dict[str, Any]:
    observed: dict[str, Any] = {}
    for cohort in ("clean", "severity_2", "severity_4", "between"):
        rows = np.flatnonzero(data["cohorts"] == cohort)
        observed[cohort] = {"actions": int(len(rows)), "matches": len(set(data["match_ids"][rows].tolist()))}
    observed["clean"]["joint_class_support"] = [int(np.sum(data["labels"][data["cohorts"] == "clean"] == index)) for index in range(4)]
    observed["between"]["role"] = EXPECTED_SUPPORT["between"]["role"]
    observed["view_count_support"] = {count: int(np.sum(data["view_counts"] == count)) for count in (2, 3, 4)}
    _check(observed == EXPECTED_SUPPORT, f"Validation support mismatch: {observed}")
    return observed


def _load_ensemble(config: dict[str, Any]) -> dict[str, Any]:
    source = config["inputs"]["ensemble"]
    run_dir = Path(source["run_dir"])
    manifest = _read_json(run_dir / "artifact_manifest.json")
    expected_manifest = {name: source["sha256"][name] for name in ENSEMBLE_FILENAMES if name != "artifact_manifest.json"}
    _check(manifest.get("format_version") == 1 and manifest.get("files") == expected_manifest, "Ensemble artifact manifest differs from the pinned files")
    report = _read_json(run_dir / "ensemble_review.json")
    replay_source = _read_json(run_dir / "replay_source.json")
    _check(report.get("status") == "completed" and _nested(report, "experiment", "id") == "boundaryvar-ensemble-review", "Ensemble source is not the completed frozen review")
    _check(_nested(report, "scope", "validation_only") is True and _nested(report, "scope", "test_evaluated") is False, "Ensemble source test/validation lock failed")
    _check(_nested(report, "scope", "calibration_unlocked") is False and _nested(report, "scope", "promotion") is False, "Ensemble source calibration/promotion lock failed")
    _check(replay_source.get("config_sha256") == _nested(report, "provenance", "config_file_sha256"), "Ensemble replay/config provenance differs")
    _check(isinstance(replay_source.get("code_revision"), str) and bool(replay_source["code_revision"]), "Ensemble code revision is missing")
    ensemble_inputs = _nested(report, "provenance", "input_hashes")
    _check(isinstance(ensemble_inputs, dict), "Ensemble input provenance is missing")
    for candidate in config["inputs"]["candidates"]:
        member = ensemble_inputs.get(candidate["ensemble_run_id"])
        _check(isinstance(member, dict), f"seed={candidate['seed']}: ensemble member provenance is missing")
        _check(_nested(member, "sha256", "best.safetensors") == candidate["checkpoint_sha256"], f"seed={candidate['seed']}: checkpoint differs from ensemble member")
    fields, rows = _read_csv(run_dir / "predictions.csv")
    required = {
        "action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label", "view_count", "view_ids", "candidate_set",
        "ensemble_joint_prediction_index", "ensemble_binary_prediction_index", "ensemble_confidence", "ensemble_candidate_nll",
        "ensemble_joint_error", "ensemble_binary_error", "ensemble_out_of_set_error", "ensemble_out_of_set_probability_mass",
        *(f"ensemble_{column}" for column in PROBABILITY_COLUMNS),
    }
    for seed in SEEDS:
        required.update({f"seed_{seed}_{column}" for column in PROBABILITY_COLUMNS})
        required.update({f"seed_{seed}_joint_prediction_index", f"seed_{seed}_binary_prediction_index", f"seed_{seed}_confidence"})
    _check(not (required - set(fields)), "Ensemble predictions lack required columns")
    by_action = {_integer_text(row["action_id"], "action_id"): row for row in rows}
    _check(len(by_action) == len(rows) and tuple(sorted(by_action)) == EXPECTED_ACTION_IDS, "Ensemble action IDs differ from 0 through 410 excluding 221")
    count = len(EXPECTED_ACTION_IDS)
    result: dict[str, Any] = {
        "action_ids": np.asarray(EXPECTED_ACTION_IDS, dtype=np.int64),
        "match_ids": np.empty(count, dtype=object),
        "cohorts": np.empty(count, dtype=object),
        "labels": np.empty(count, dtype=np.int64),
        "historical_labels": np.empty(count, dtype=np.int64),
        "view_counts": np.empty(count, dtype=np.int64),
        "view_ids": [],
        "candidate_masks": np.zeros((count, 4), dtype=np.bool_),
        "individual_probabilities": np.empty((3, count, 4), dtype=np.float64),
        "individual_decisions": np.empty((3, count), dtype=np.int64),
        "ensemble_probabilities": np.empty((count, 4), dtype=np.float64),
        "ensemble_decisions": np.empty(count, dtype=np.int64),
        "ensemble_binary_decisions": np.empty(count, dtype=np.int64),
        "candidate_nll": np.full(count, np.nan, dtype=np.float64),
        "joint_error": np.full(count, np.nan, dtype=np.float64),
        "binary_error": np.full(count, np.nan, dtype=np.float64),
        "out_of_set_error": np.full(count, np.nan, dtype=np.float64),
        "out_of_set_probability_mass": np.full(count, np.nan, dtype=np.float64),
        "records": [],
        "source_report": report,
        "replay_source": replay_source,
    }
    for position, action_id in enumerate(EXPECTED_ACTION_IDS):
        raw = by_action[action_id]
        location = f"ensemble predictions action_id={action_id}"
        view_count = _integer_text(raw["view_count"], "view_count")
        view_ids = _view_ids_text(raw["view_ids"], "view_ids")
        _check(2 <= view_count <= 4 and len(view_ids) == view_count, f"Every action requires 2 through 4 valid views at {location}")
        cohort = raw["cohort"]
        _check(cohort in {"clean", "severity_2", "severity_4", "between"}, f"Unexpected cohort at {location}")
        label = _integer_text(raw["joint_label"], "joint_label")
        historical_label = _integer_text(raw["historical_label"], "historical_label")
        if cohort == "clean":
            _check(0 <= label < 4, f"Invalid clean joint label at {location}")
        else:
            _check(label == -1 and historical_label == -1, f"Non-clean label sentinels differ at {location}")
        _check(_bool_text(raw["supervision_mask"], "supervision_mask") == (cohort != "between"), f"Supervision mask mismatch at {location}")
        candidates = _candidate_set_text(raw["candidate_set"])
        expected_candidates = [label] if cohort == "clean" else [1, 2] if cohort == "severity_2" else [2, 3] if cohort == "severity_4" else []
        _check(candidates == expected_candidates, f"Candidate-set mismatch at {location}")
        result["match_ids"][position] = raw["match_id"]
        result["cohorts"][position] = cohort
        result["labels"][position] = label
        result["historical_labels"][position] = historical_label
        result["view_counts"][position] = view_count
        result["view_ids"].append(view_ids)
        result["candidate_masks"][position, candidates] = True
        probabilities = _probability_vector(raw, tuple(f"ensemble_{column}" for column in PROBABILITY_COLUMNS), location)
        result["ensemble_probabilities"][position] = probabilities
        decision = _integer_text(raw["ensemble_joint_prediction_index"], "ensemble_joint_prediction_index")
        _check(decision == int(probabilities.argmax()), f"Saved ensemble argmax differs at {location}")
        result["ensemble_decisions"][position] = decision
        binary = _integer_text(raw["ensemble_binary_prediction_index"], "ensemble_binary_prediction_index")
        _check(binary == int(probabilities[1:].sum(dtype=np.float64) >= 0.5), f"Saved ensemble binary decision differs at {location}")
        result["ensemble_binary_decisions"][position] = binary
        _check(abs(_finite_text(raw["ensemble_confidence"], "ensemble_confidence") - float(probabilities.max())) <= 1e-12, f"Saved ensemble confidence differs at {location}")
        for seed_index, seed in enumerate(SEEDS):
            individual = _probability_vector(raw, tuple(f"seed_{seed}_{column}" for column in PROBABILITY_COLUMNS), location)
            result["individual_probabilities"][seed_index, position] = individual
            individual_decision = _integer_text(raw[f"seed_{seed}_joint_prediction_index"], "individual decision")
            _check(individual_decision == int(individual.argmax()), f"Saved seed={seed} argmax differs at {location}")
            result["individual_decisions"][seed_index, position] = individual_decision
        mean_probability = result["individual_probabilities"][:, position, :].mean(axis=0, dtype=np.float64)
        _check(float(np.max(np.abs(mean_probability - probabilities))) <= 1e-12, f"Saved ensemble is not the frozen arithmetic mean at {location}")
        eligible = cohort != "between"
        for field, destination in (
            ("ensemble_candidate_nll", "candidate_nll"),
            ("ensemble_out_of_set_probability_mass", "out_of_set_probability_mass"),
        ):
            if eligible:
                result[destination][position] = _finite_text(raw[field], field)
            else:
                _check(raw[field] == "", f"Between row unexpectedly has {field} at {location}")
        if cohort == "clean":
            for field, destination in (("ensemble_joint_error", "joint_error"), ("ensemble_binary_error", "binary_error")):
                value = _finite_text(raw[field], field)
                _check(value in {0.0, 1.0}, f"Saved error must be binary at {location}")
                result[destination][position] = value
            _check(raw["ensemble_out_of_set_error"] == "", f"Clean row unexpectedly has out-of-set error at {location}")
        elif eligible:
            value = _finite_text(raw["ensemble_out_of_set_error"], "ensemble_out_of_set_error")
            _check(value in {0.0, 1.0}, f"Saved out-of-set error must be binary at {location}")
            result["out_of_set_error"][position] = value
            _check(raw["ensemble_joint_error"] == "" and raw["ensemble_binary_error"] == "", f"Grey row unexpectedly has clean error at {location}")
        else:
            _check(raw["ensemble_joint_error"] == "" and raw["ensemble_binary_error"] == "" and raw["ensemble_out_of_set_error"] == "", f"Between row has a forbidden error at {location}")
        result["records"].append(raw)
    result["match_ids"] = np.asarray(result["match_ids"].tolist(), dtype=str)
    result["cohorts"] = np.asarray(result["cohorts"].tolist(), dtype=str)
    result["supports"] = _validate_support(result)
    return result


def _normalized_js_from_joint(view_probabilities: np.ndarray) -> float:
    probabilities = np.asarray(view_probabilities, dtype=np.float64)
    _check(probabilities.ndim == 2 and probabilities.shape[0] >= 2 and probabilities.shape[1] == 4, "JS requires at least two [4] joint distributions")
    _check(np.isfinite(probabilities).all() and ((probabilities >= 0.0) & (probabilities <= 1.0)).all(), "JS probabilities must be finite and in [0,1]")
    _check(np.all(np.abs(probabilities.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-12), "JS probability rows must sum to one")
    q = np.column_stack([probabilities[:, 0], probabilities[:, 1:].sum(axis=1, dtype=np.float64)])
    mixture = q.mean(axis=0, dtype=np.float64)
    mixture_entropy = -np.sum(mixture * np.log(np.clip(mixture, 1e-15, 1.0)), dtype=np.float64)
    entropies = -np.sum(q * np.log(np.clip(q, 1e-15, 1.0)), axis=1, dtype=np.float64)
    divergence = (mixture_entropy - entropies.mean(dtype=np.float64)) / math.log(probabilities.shape[0])
    return float(np.clip(divergence, 0.0, 1.0))


def offence_js_score(seed_view_probabilities: np.ndarray) -> float:
    probabilities = np.asarray(seed_view_probabilities, dtype=np.float64)
    _check(probabilities.ndim == 3 and probabilities.shape[0] == 3 and probabilities.shape[2] == 4, "Ensemble JS requires [3 seeds, valid views, 4 classes]")
    _check(np.isfinite(probabilities).all() and ((probabilities >= 0.0) & (probabilities <= 1.0)).all(), "Per-seed JS probabilities must be finite and in [0,1]")
    _check(np.all(np.abs(probabilities.sum(axis=2, dtype=np.float64) - 1.0) <= 1e-12), "Per-seed JS probability rows must sum to one")
    return _normalized_js_from_joint(probabilities.mean(axis=0, dtype=np.float64))


def proper_subsets(view_ids: list[str] | tuple[str, ...]) -> list[tuple[str, ...]]:
    _check(len(view_ids) >= 2 and len(set(view_ids)) == len(view_ids), "Subset instability requires at least two unique valid views")
    return [subset for size in range(1, len(view_ids)) for subset in itertools.combinations(view_ids, size)]


def subset_denominator(view_count: int) -> int:
    _check(view_count >= 2, "Subset denominator requires at least two views")
    return (1 << view_count) - 2


def subset_instability_score(seed_subset_probabilities: np.ndarray, full_prediction: int) -> float:
    probabilities = np.asarray(seed_subset_probabilities, dtype=np.float64)
    _check(probabilities.ndim == 3 and probabilities.shape[1] == 3 and probabilities.shape[2] == 4, "Ensemble SI requires [proper subsets, 3 seeds, 4 classes]")
    _check(probabilities.shape[0] >= 1 and 0 <= full_prediction < 4, "Subset instability inputs are invalid")
    _check(np.isfinite(probabilities).all() and ((probabilities >= 0.0) & (probabilities <= 1.0)).all(), "Subset probabilities must be finite and in [0,1]")
    _check(np.all(np.abs(probabilities.sum(axis=2, dtype=np.float64) - 1.0) <= 1e-12), "Subset probability rows must sum to one")
    averaged = probabilities.mean(axis=1, dtype=np.float64)
    return float(np.mean(1.0 - averaged[:, full_prediction], dtype=np.float64))


def compute_ensemble_scores(data: dict[str, Any], candidates: dict[int, dict[str, Any]]) -> dict[str, np.ndarray]:
    count = len(data["action_ids"])
    scores = {
        "maximum_confidence": 1.0 - data["ensemble_probabilities"].max(axis=1).astype(np.float64),
        "offence_js": np.empty(count, dtype=np.float64),
        "subset_instability": np.empty(count, dtype=np.float64),
    }
    for index, view_ids in enumerate(data["view_ids"]):
        per_view = np.empty((3, len(view_ids), 4), dtype=np.float64)
        for seed_index, seed in enumerate(SEEDS):
            for view_index, view_id in enumerate(view_ids):
                per_view[seed_index, view_index] = candidates[seed]["subsets"][index][(view_id,)]
        scores["offence_js"][index] = offence_js_score(per_view)
        subsets = proper_subsets(view_ids)
        _check(len(subsets) == subset_denominator(len(view_ids)), "Proper-subset denominator mismatch")
        subset_probabilities = np.empty((len(subsets), 3, 4), dtype=np.float64)
        for subset_index, subset in enumerate(subsets):
            for seed_index, seed in enumerate(SEEDS):
                subset_probabilities[subset_index, seed_index] = candidates[seed]["subsets"][index][subset]
        scores["subset_instability"][index] = subset_instability_score(subset_probabilities, int(data["ensemble_decisions"][index]))
    _check(all(np.isfinite(values).all() for values in scores.values()), "Non-finite ensemble ranking score")
    return scores


def _load_candidate(config: dict[str, Any], expected: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    seed = expected["seed"]
    run_id = expected["run_id"]
    run_dir = Path(expected["run_dir"])
    provenance = _read_json(run_dir / "provenance.json")
    metrics = _read_json(run_dir / "metrics.json")
    resolved = _read_yaml(run_dir / "resolved_analysis_config.yaml")
    _check(_nested(provenance, "run", "run_id") == run_id, f"seed={seed}: provenance run_id mismatch")
    _check(Path(_nested(provenance, "run", "path") or "").name == run_id, f"seed={seed}: provenance run path mismatch")
    _check(_nested(provenance, "run", "checkpoint_sha256") == expected["checkpoint_sha256"], f"seed={seed}: checkpoint hash mismatch")
    _check(_nested(provenance, "run", "source", "code_revision") == config["audit"]["source_provenance"]["candidate_code_revision"], f"seed={seed}: candidate code revision mismatch")
    _check(_nested(provenance, "run", "source", "config_sha256") == config["audit"]["source_provenance"]["candidate_config_sha256"], f"seed={seed}: candidate source config mismatch")
    source_provenance_expected = config["audit"]["source_provenance"]
    _check(_nested(provenance, "validation_cache", "sha256") == source_provenance_expected["validation_cache_sha256"], f"seed={seed}: validation cache hash mismatch")
    _check(_nested(provenance, "validation_cache", "cache_id") == source_provenance_expected["validation_cache_id"], f"seed={seed}: validation cache ID mismatch")
    _check(_nested(provenance, "validation_cache", "provenance_sha256") == source_provenance_expected["validation_cache_provenance_sha256"], f"seed={seed}: cache sidecar hash mismatch")
    cache_record = _nested(provenance, "validation_cache", "provenance")
    _check(_nested(cache_record, "cache_identity", "split") == "validation" and cache_record.get("split") == "validation", f"seed={seed}: candidate cache is not validation")
    _check(cache_record.get("evaluation_performed") is False and cache_record.get("partial") is False and cache_record.get("smoke_cache") is False, f"seed={seed}: cache provenance lock failed")
    _check(_nested(cache_record, "cache_identity", "code_revision") == source_provenance_expected["candidate_code_revision"], f"seed={seed}: cache code revision mismatch")
    _check(metrics.get("run_id") == run_id and metrics.get("split") == "validation", f"seed={seed}: metrics run/split mismatch")
    _check(metrics.get("mode") == "scientific_validation_analysis" and metrics.get("pipeline_validation_only") is False and metrics.get("test_evaluated") is False, f"seed={seed}: metrics scientific/test locks failed")
    subset_evaluation = metrics.get("subset_evaluation", {})
    _check(subset_evaluation.get("actions") == 410 and subset_evaluation.get("matches") == 45 and subset_evaluation.get("prediction_rows") == subset_evaluation.get("expected_rows") == 1938, f"seed={seed}: saved subset counts differ")
    _check(resolved.get("run_dir") == _nested(provenance, "run", "path") and resolved.get("validation_cache") == _nested(provenance, "validation_cache", "path"), f"seed={seed}: resolved paths differ from provenance")
    _check(resolved.get("split") == "validation" and resolved.get("mode") == "scientific_validation_analysis" and resolved.get("allow_smoke") is False, f"seed={seed}: resolved analysis locks failed")
    _check(resolved.get("batch_size") == 64 and resolved.get("primary_prediction") == "all_available_views", f"seed={seed}: resolved analysis protocol differs")
    summary_fields, summary_rows = _read_csv(run_dir / "per_action_summary.csv")
    summary_required = {"run_id", "training_seed", "action_id", "match_id", "cohort", "view_count", "available_view_ids", "subset_count", "full_joint_prediction_index", "normalized_generalized_js", "subset_instability", *(f"full_{column}" for column in PROBABILITY_COLUMNS)}
    _check(not (summary_required - set(summary_fields)), f"seed={seed}: per-action summary lacks required columns")
    summary_by_action = {_integer_text(row["action_id"], "action_id"): row for row in summary_rows}
    _check(len(summary_by_action) == 410 and tuple(sorted(summary_by_action)) == EXPECTED_ACTION_IDS, f"seed={seed}: summary action IDs differ")
    long_fields, long_rows = _read_csv(run_dir / "predictions_long.csv.gz")
    long_required = {"run_id", "training_seed", "action_id", "match_id", "cohort", "view_count", "subset_mask", "subset_view_ids", "subset_size", "is_primary_all_available_views", "joint_prediction_index", "confidence", "confidence_kind", "candidate_nll", "out_of_set_decision_error", *PROBABILITY_COLUMNS}
    _check(not (long_required - set(long_fields)), f"seed={seed}: long predictions lack required columns")
    _check(len(long_rows) == 1938, f"seed={seed}: expected 1938 long rows, found {len(long_rows)}")
    grouped: dict[int, list[dict[str, str]]] = {action_id: [] for action_id in EXPECTED_ACTION_IDS}
    for raw in long_rows:
        action_id = _integer_text(raw["action_id"], "action_id")
        _check(action_id in grouped, f"seed={seed}: unexpected action_id={action_id}")
        grouped[action_id].append(raw)
    subsets_by_action: list[dict[tuple[str, ...], np.ndarray]] = []
    max_full_probability_error = 0.0
    max_legacy_js_error = 0.0
    max_legacy_si_error = 0.0
    for index, action_id in enumerate(EXPECTED_ACTION_IDS):
        location = f"seed={seed} action_id={action_id}"
        rows_for_action = grouped[action_id]
        view_ids = data["view_ids"][index]
        view_count = len(view_ids)
        expected_count = (1 << view_count) - 1
        _check(len(rows_for_action) == expected_count, f"{location}: incomplete subset enumeration")
        full_rows = [row for row in rows_for_action if _bool_text(row["is_primary_all_available_views"], "is_primary_all_available_views")]
        _check(len(full_rows) == 1, f"{location}: expected exactly one full-view row")
        full_mask = full_rows[0]["subset_mask"]
        _check(len(full_mask) == 4 and set(full_mask) <= {"0", "1"} and full_mask.count("1") == view_count, f"{location}: invalid full-view mask")
        full_positions = [position for position, value in enumerate(full_mask) if value == "1"]
        _check(_view_ids_text(full_rows[0]["subset_view_ids"], "subset_view_ids") == view_ids, f"{location}: full view IDs differ")
        by_mask: dict[str, dict[str, str]] = {}
        probabilities_by_mask: dict[str, np.ndarray] = {}
        for raw in rows_for_action:
            mask = raw["subset_mask"]
            _check(mask not in by_mask, f"{location}: duplicate subset mask {mask}")
            by_mask[mask] = raw
            probabilities_by_mask[mask] = _probability_vector(raw, PROBABILITY_COLUMNS, location)
            _check(raw["run_id"] == run_id and _integer_text(raw["training_seed"], "training_seed") == seed, f"{location}: long run/seed mismatch")
            _check(raw["match_id"] == data["match_ids"][index] and raw["cohort"] == data["cohorts"][index], f"{location}: long metadata mismatch")
            _check(_integer_text(raw["view_count"], "view_count") == view_count, f"{location}: long view count mismatch")
        expected_masks: dict[str, tuple[str, ...]] = {}
        for code in range(1, 1 << view_count):
            global_mask = ["0"] * 4
            selected_ids = []
            for local_position, global_position in enumerate(full_positions):
                if (code >> local_position) & 1:
                    global_mask[global_position] = "1"
                    selected_ids.append(view_ids[local_position])
            expected_masks["".join(global_mask)] = tuple(selected_ids)
        _check(set(by_mask) == set(expected_masks), f"{location}: valid-view subset masks differ from complete enumeration")
        subsets: dict[tuple[str, ...], np.ndarray] = {}
        for mask, selected_ids in expected_masks.items():
            raw = by_mask[mask]
            probabilities = probabilities_by_mask[mask]
            subsets[selected_ids] = probabilities
            _check(_view_ids_text(raw["subset_view_ids"], "subset_view_ids") == list(selected_ids), f"{location}: subset IDs differ from mask")
            _check(_integer_text(raw["subset_size"], "subset_size") == len(selected_ids), f"{location}: subset size mismatch")
            _check(_bool_text(raw["is_primary_all_available_views"], "is_primary_all_available_views") == (len(selected_ids) == view_count), f"{location}: primary flag mismatch")
            decision = _integer_text(raw["joint_prediction_index"], "joint_prediction_index")
            _check(decision == int(probabilities.argmax()), f"{location}: subset argmax mismatch")
            _check(abs(_finite_text(raw["confidence"], "confidence") - float(probabilities.max())) <= 1e-12 and raw["confidence_kind"] == "raw_max_joint_uncalibrated", f"{location}: confidence mismatch")
            candidate_mask = data["candidate_masks"][index]
            if data["cohorts"][index] == "between":
                _check(raw["candidate_nll"] == "" and raw["out_of_set_decision_error"] == "", f"{location}: Between has forbidden candidate metrics")
            else:
                mass = float(np.sum(probabilities * candidate_mask, dtype=np.float64))
                expected_nll = -math.log(float(np.clip(mass, 1e-12, 1.0)))
                _check(abs(_finite_text(raw["candidate_nll"], "candidate_nll") - expected_nll) <= 1e-12, f"{location}: candidate NLL/candidate-set mismatch")
                expected_out = float(not candidate_mask[decision])
                _check(_finite_text(raw["out_of_set_decision_error"], "out_of_set_decision_error") == expected_out, f"{location}: out-of-set/candidate-set mismatch")
        full_probability = subsets[tuple(view_ids)]
        saved_probability = data["individual_probabilities"][SEEDS.index(seed), index]
        probability_error = float(np.max(np.abs(full_probability - saved_probability)))
        max_full_probability_error = max(max_full_probability_error, probability_error)
        _check(probability_error <= 1e-5, f"{location}: full-view/saved individual probability error exceeds 1e-5")
        _check(int(full_probability.argmax()) == int(data["individual_decisions"][SEEDS.index(seed), index]), f"{location}: full-view/saved individual decision differs")
        summary = summary_by_action[action_id]
        _check(summary["run_id"] == run_id and _integer_text(summary["training_seed"], "training_seed") == seed, f"{location}: summary run/seed mismatch")
        _check(summary["match_id"] == data["match_ids"][index] and summary["cohort"] == data["cohorts"][index], f"{location}: summary metadata mismatch")
        _check(_integer_text(summary["view_count"], "view_count") == view_count and _view_ids_text(summary["available_view_ids"], "available_view_ids") == view_ids, f"{location}: summary view alignment mismatch")
        _check(_integer_text(summary["subset_count"], "subset_count") == expected_count, f"{location}: summary subset count mismatch")
        _check(_integer_text(summary["full_joint_prediction_index"], "full_joint_prediction_index") == int(full_probability.argmax()), f"{location}: summary full decision mismatch")
        summary_full = _probability_vector(summary, tuple(f"full_{column}" for column in PROBABILITY_COLUMNS), location)
        _check(float(np.max(np.abs(summary_full - full_probability))) <= 1e-12, f"{location}: summary/long full probabilities differ")
        single = np.asarray([subsets[(view_id,)] for view_id in view_ids], dtype=np.float64)
        old_js = _normalized_js_from_joint(single)
        old_si = float(np.mean([1.0 - subsets[subset][int(full_probability.argmax())] for subset in proper_subsets(view_ids)], dtype=np.float64))
        js_error = abs(old_js - _finite_text(summary["normalized_generalized_js"], "normalized_generalized_js"))
        si_error = abs(old_si - _finite_text(summary["subset_instability"], "subset_instability"))
        max_legacy_js_error = max(max_legacy_js_error, js_error)
        max_legacy_si_error = max(max_legacy_si_error, si_error)
        _check(js_error <= 1e-12 and si_error <= 1e-12, f"{location}: legacy JS/SI scalar reproduction exceeds 1e-12")
        subsets_by_action.append(subsets)
    return {
        "seed": seed,
        "run_id": run_id,
        "selected_epoch": expected["selected_epoch"],
        "ensemble_run_id": expected["ensemble_run_id"],
        "checkpoint_sha256": expected["checkpoint_sha256"],
        "cache_id": source_provenance_expected["validation_cache_id"],
        "cache_sha256": source_provenance_expected["validation_cache_sha256"],
        "cache_provenance_sha256": source_provenance_expected["validation_cache_provenance_sha256"],
        "test_evaluated": False,
        "subsets": subsets_by_action,
        "max_full_view_saved_probability_error": max_full_probability_error,
        "max_legacy_js_error": max_legacy_js_error,
        "max_legacy_si_error": max_legacy_si_error,
        "subset_rows": len(long_rows),
        "analysis_source_sha256": provenance.get("analysis_source_sha256"),
    }


def _load_review_data(config: dict[str, Any]) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    data = _load_ensemble(config)
    candidates = {expected["seed"]: _load_candidate(config, expected, data) for expected in config["inputs"]["candidates"]}
    return data, candidates


def tie_group_risk_coverage(errors: np.ndarray, uncertainties: np.ndarray, action_ids: np.ndarray) -> dict[str, Any]:
    errors = np.asarray(errors, dtype=np.float64)
    uncertainties = np.asarray(uncertainties, dtype=np.float64)
    action_ids = np.asarray(action_ids, dtype=np.int64)
    _check(errors.shape == uncertainties.shape == action_ids.shape and errors.ndim == 1 and errors.size > 0, "Risk curve inputs must be nonempty matching vectors")
    _check(np.isfinite(errors).all() and ((errors == 0.0) | (errors == 1.0)).all(), "Risk curve errors must be finite binary values")
    _check(np.isfinite(uncertainties).all(), "Risk curve uncertainties must be finite")
    order = np.lexsort((action_ids, uncertainties))
    sorted_uncertainties = uncertainties[order]
    sorted_errors = errors[order]
    sorted_ids = action_ids[order]
    points = [{"coverage": 0.0, "risk": 0.0, "selected_count": 0, "cumulative_errors": 0.0, "uncertainty": None, "action_ids": []}]
    start = 0
    cumulative_errors = 0.0
    while start < len(errors):
        end = start + 1
        while end < len(errors) and sorted_uncertainties[end] == sorted_uncertainties[start]:
            end += 1
        cumulative_errors = float(cumulative_errors + sorted_errors[start:end].sum(dtype=np.float64))
        points.append({
            "coverage": float(end / len(errors)),
            "risk": float(cumulative_errors / end),
            "selected_count": int(end),
            "cumulative_errors": cumulative_errors,
            "uncertainty": float(sorted_uncertainties[start]),
            "action_ids": sorted_ids[start:end].tolist(),
        })
        start = end
    coverage = np.asarray([point["coverage"] for point in points], dtype=np.float64)
    risk = np.asarray([point["risk"] for point in points], dtype=np.float64)
    aurc = float(np.sum((coverage[1:] - coverage[:-1]) * (risk[1:] + risk[:-1]) / np.float64(2.0), dtype=np.float64))
    _check(points[-1]["coverage"] == 1.0 and math.isfinite(aurc), "Risk curve is incomplete or non-finite")
    return {"support": len(errors), "tie_groups": len(points) - 1, "aurc": aurc, "points": points}


def paired_match_cluster_bootstrap(
    errors: np.ndarray,
    scores: dict[str, np.ndarray],
    match_ids: np.ndarray,
    action_ids: np.ndarray,
    *,
    resamples: int = 10000,
    seed: int = 20261216,
) -> dict[str, Any]:
    errors = np.asarray(errors, dtype=np.float64)
    match_ids = np.asarray(match_ids, dtype=np.str_)
    action_ids = np.asarray(action_ids, dtype=np.int64)
    _check(errors.ndim == 1 and errors.size > 0 and errors.shape == match_ids.shape == action_ids.shape, "Bootstrap inputs must be nonempty matching vectors")
    _check(set(scores) == set(METHODS), "Bootstrap requires all three frozen rankings")
    for values in scores.values():
        _check(np.asarray(values).shape == errors.shape and np.isfinite(values).all(), "Bootstrap score shape/finite check failed")
    ordered_matches = np.asarray(sorted(set(match_ids.tolist())), dtype=str)
    _check(len(ordered_matches) > 0 and isinstance(resamples, int) and resamples > 0, "Bootstrap matches/replicates are invalid")
    match_rows = {match: np.flatnonzero(match_ids == match) for match in ordered_matches.tolist()}
    rng = np.random.default_rng(seed)
    cluster_indices = rng.integers(0, len(ordered_matches), size=(resamples, len(ordered_matches)))
    replicates = []
    for replicate, draw in enumerate(cluster_indices):
        sampled = np.concatenate([match_rows[ordered_matches[index]] for index in draw])
        curves = {method: tie_group_risk_coverage(errors[sampled], scores[method][sampled], action_ids[sampled]) for method in METHODS}
        reference = curves["maximum_confidence"]["aurc"]
        row: dict[str, Any] = {"replicate": replicate, "sampled_match_ids": json.dumps(ordered_matches[draw].tolist(), ensure_ascii=False, separators=(",", ":"))}
        for method in METHODS:
            row[f"{method}_aurc"] = curves[method]["aurc"]
        for method in ALTERNATIVES:
            row[f"{method}_delta"] = float(curves[method]["aurc"] - reference)
        replicates.append(row)
    deltas = {method: np.asarray([row[f"{method}_delta"] for row in replicates], dtype=np.float64) for method in ALTERNATIVES}
    valid = all(np.isfinite(values).all() for values in deltas.values())
    summary: dict[str, Any] = {
        "seed": seed,
        "resamples": resamples,
        "valid_resamples": resamples if valid else 0,
        "ordered_matches": ordered_matches.tolist(),
        "cluster_size": len(ordered_matches),
        "method": "paired match-cluster bootstrap with identical sampled rows and complete tie-group curves for every ranking",
        "quantile_method": "linear",
        "quantiles": [0.0125, 0.9875],
        "status": "computed" if valid else "INVALID",
        "intervals": {},
    }
    if valid:
        for method, values in deltas.items():
            lower, upper = np.quantile(values, [0.0125, 0.9875], method="linear")
            summary["intervals"][method] = {"lower": float(lower), "upper": float(upper)}
    return {"replicates": replicates, "summary": summary}


def run_synthetic_checks() -> dict[str, Any]:
    curve = tie_group_risk_coverage(
        np.asarray([1.0, 0.0, 0.0, 1.0]),
        np.asarray([0.5, 0.5, 0.5, 0.1]),
        np.asarray([20, 10, 30, 40]),
    )
    _check(curve["support"] == 4 and curve["tie_groups"] == 2 and len(curve["points"]) == 3, "Synthetic complete-tie grouping failed")
    _check(curve["points"][1]["selected_count"] == 1 and curve["points"][2]["selected_count"] == 4, "Synthetic complete-tie boundary failed")
    _check(curve["points"][2]["action_ids"] == [10, 20, 30] and abs(curve["aurc"] - 0.6875) <= 1e-15, "Synthetic tie export/AURC check failed")
    absent = np.asarray([
        [[0.8, 0.1, 0.05, 0.05], [0.2, 0.3, 0.3, 0.2]],
        [[0.7, 0.1, 0.1, 0.1], [0.1, 0.3, 0.4, 0.2]],
        [[0.6, 0.2, 0.1, 0.1], [0.3, 0.2, 0.3, 0.2]],
    ], dtype=np.float64)
    expected_js = _normalized_js_from_joint(absent.mean(axis=0, dtype=np.float64))
    _check(offence_js_score(absent) == expected_js and absent.shape[1] == 2, "Synthetic absent-view exclusion failed")
    for view_count in (2, 3, 4):
        view_ids = tuple(f"view_{index}" for index in range(view_count))
        subsets = proper_subsets(view_ids)
        _check(len(subsets) == subset_denominator(view_count) == (1 << view_count) - 2, f"Synthetic denominator failed for {view_count} views")
        values = np.full((len(subsets), 3, 4), 0.25, dtype=np.float64)
        _check(subset_instability_score(values, 2) == 0.75, f"Synthetic SI failed for {view_count} views")
    synthetic_errors = np.asarray([0.0, 1.0, 1.0, 0.0])
    synthetic_matches = np.asarray(["match_b", "match_b", "match_a", "match_a"])
    synthetic_ids = np.asarray([3, 2, 1, 0])
    synthetic_scores = {
        "maximum_confidence": np.asarray([0.1, 0.2, 0.3, 0.4]),
        "offence_js": np.asarray([0.4, 0.3, 0.2, 0.1]),
        "subset_instability": np.asarray([0.2, 0.2, 0.4, 0.4]),
    }
    bootstrap = paired_match_cluster_bootstrap(synthetic_errors, synthetic_scores, synthetic_matches, synthetic_ids, resamples=8, seed=3)
    sampled = [json.loads(row["sampled_match_ids"]) for row in bootstrap["replicates"]]
    _check(any(len(set(draw)) < len(draw) for draw in sampled), "Synthetic bootstrap did not exercise duplicate clusters")
    _check(bootstrap["summary"]["ordered_matches"] == ["match_a", "match_b"] and bootstrap["summary"]["valid_resamples"] == 8, "Synthetic bootstrap ordering/finite check failed")
    synthetic_data = {
        "action_ids": np.asarray([7]),
        "view_ids": [["clip_0", "clip_2"]],
        "ensemble_probabilities": np.asarray([[0.4, 0.3, 0.2, 0.1]]),
        "ensemble_decisions": np.asarray([0]),
    }
    synthetic_candidates = {}
    for seed_index, seed in enumerate(SEEDS):
        single = absent[seed_index]
        full = single.mean(axis=0, dtype=np.float64)
        synthetic_candidates[seed] = {"subsets": [{("clip_0",): single[0], ("clip_2",): single[1], ("clip_0", "clip_2"): full}]}
    aggregated = compute_ensemble_scores(synthetic_data, synthetic_candidates)
    _check(aggregated["offence_js"][0] == expected_js, "Synthetic ensemble seed/view aggregation failed")
    expected_si = float(np.mean([1.0 - absent[:, view_index, 0].mean(dtype=np.float64) for view_index in range(2)], dtype=np.float64))
    _check(abs(aggregated["subset_instability"][0] - expected_si) <= 1e-15, "Synthetic ensemble subset aggregation failed")
    return {
        "status": "passed",
        "complete_ties": True,
        "absent_views": True,
        "seed_averaged_ensemble_scores": True,
        "subset_denominators": {str(count): subset_denominator(count) for count in (2, 3, 4)},
        "duplicate_bootstrap_clusters": True,
        "scientific_inputs_used": False,
        "temporary_files_created": False,
    }


def _implementation_source(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package_dir = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package_dir / "runtime.py",
        package_dir / "threshold_reporting.py",
        package_dir / "objectives.py",
        package_dir.parents[1] / "experiments" / "run_selective_ranking_review.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


def _new_output_dir(config: dict[str, Any], audit: bool) -> Path:
    root = Path(config["reporting"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    suffix = "-audit" if audit else ""
    output_dir = root / f"{config['experiment']['id']}{suffix}-{new_run_id()}"
    output_dir.mkdir(parents=False, exist_ok=False)
    return output_dir


def _write_artifact_manifest(output_dir: Path) -> Path:
    path = output_dir / "artifact_manifest.json"
    files = sorted(item for item in output_dir.iterdir() if item.is_file() and item != path)
    _write_json(path, {"format_version": 1, "files": {item.name: _sha256(item) for item in files}})
    return path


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
        "scope": {"validation_only": True, "cpu_only": True, "test_evaluated": False, "test_unlocked": False, "calibration_unlocked": False, "promotion": False, "deployment_claim": False},
        "outcomes_computed": False,
        "ensemble_scores_computed": False,
        "ensemble_errors_computed": False,
        "risk_curves_computed": False,
        "aurcs_computed": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "decision": {"status": "INVALID", "reason": "Audit has not passed; no co-primary conclusion is available"},
        "failures": [],
    }


def _write_audit_outputs(output_dir: Path, audit: dict[str, Any], audit_source: dict[str, Any], source: dict[str, Any]) -> None:
    _write_json(output_dir / "audit_source.json", audit_source)
    _write_json(output_dir / "environment.json", environment_info())
    audit["implementation_source_sha256"] = source["source_sha256"]
    audit["completed_at"] = _timestamp()
    _write_json(output_dir / "audit.json", audit)
    _write_artifact_manifest(output_dir)


def audit_selective_ranking_review(config_path: str | Path) -> tuple[Path, bool]:
    config = load_selective_ranking_review_config(config_path)
    output_dir = _new_output_dir(config, audit=True)
    source = _implementation_source(config)
    audit = _base_audit(config, output_dir)
    audit_source: dict[str, Any] = {
        "format_version": 1,
        "status": "INVALID",
        "implementation": source,
        "ensemble": None,
        "candidates": [],
        "synthetic_checks": None,
        "scientific_probability_source": "Hash-pinned saved float64 ensemble and candidate CSV predictions; no checkpoint replay",
        "outcomes_computed": False,
    }
    try:
        registry = _preflight_inputs(config)
        audit["input_hashes"] = registry
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        synthetic = run_synthetic_checks()
        audit_source["synthetic_checks"] = synthetic
        data, candidates = _load_review_data(config)
        for name, record in registry.items():
            _check(_sha256(record["path"]) == record["sha256"], f"Scientific input changed during audit: {name}")
        candidate_records = []
        for seed in SEEDS:
            candidate = candidates[seed]
            candidate_records.append({key: value for key, value in candidate.items() if key != "subsets"})
        audit_source.update({
            "status": "passed",
            "ensemble": {
                "run_id": config["inputs"]["ensemble"]["run_id"],
                "code_revision": _nested(data["source_report"], "provenance", "code_revision") or data["replay_source"].get("code_revision"),
                "source_config_sha256": data["replay_source"].get("config_sha256"),
                "source_implementation_sha256": _nested(data["source_report"], "provenance", "implementation_source_sha256"),
                "checkpoint_sha256_by_seed": {str(seed): candidates[seed]["checkpoint_sha256"] for seed in SEEDS},
                "supports": data["supports"],
                "action_order": "numeric action_id 0 through 410 excluding 221",
                "saved_errors_used_for_computation": False,
            },
            "candidates": candidate_records,
        })
        audit.update({
            "status": "passed",
            "checks": {
                "all_25_declared_input_hashes_match": True,
                "exact_action_match_cohort_label_candidate_set_view_alignment": True,
                "minimum_two_valid_views_for_all_410_actions": True,
                "all_test_evaluated_false_and_non_smoke": True,
                "checkpoint_hashes_match_frozen_ensemble_members": True,
                "shared_validation_cache_and_provenance": True,
                "finite_probability_domain_and_float64_sums": True,
                "exact_1938_complete_valid_view_only_subsets_per_run": True,
                "full_view_saved_individual_probability_tolerance": 1e-5,
                "full_view_saved_individual_decisions_exact": True,
                "legacy_per_seed_js_si_recomputed_within": 1e-12,
                "synthetic_checks_passed": True,
                "complete_case_filtering": False,
            },
            "synthetic_checks": synthetic,
            "decision": {"status": "AUDIT_PASSED", "reason": "Eligible for independent pre-outcome review; no new ensemble outcome was computed"},
            "approval_requirements": {
                "status": "approved",
                "reviewer": "nonempty independent reviewer identifier",
                "config_file_sha256": config["config_file_sha256"],
                "canonical_config_sha256": config["canonical_config_sha256"],
                "audit_json_sha256": "SHA256 of this audit.json",
                "audit_artifact_manifest_sha256": "SHA256 of this audit artifact_manifest.json",
                "input_hashes_sha256": audit["input_hashes_sha256"],
                "implementation_source_sha256": source["source_sha256"],
            },
        })
    except Exception as error:
        audit["status"] = "INVALID"
        audit["failures"] = [f"{type(error).__name__}: {error}"]
        audit["decision"] = {"status": "INVALID", "reason": "Audit failed; no performance result or co-primary interpretation is available"}
        audit_source["status"] = "INVALID"
        audit_source["failure"] = audit["failures"][0]
    _write_audit_outputs(output_dir, audit, audit_source, source)
    return output_dir, audit["status"] == "passed"


def _verify_current_inputs(registry: dict[str, Any]) -> None:
    for name, record in registry.items():
        path = Path(record["path"])
        _check(path.is_file() and _sha256(path) == record["sha256"], f"Audited input changed or is missing: {name}")


def _verify_approval(config: dict[str, Any], audit_dir: str | Path, approval_path: str | Path) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, str]]:
    audit_path = Path(audit_dir).expanduser().resolve()
    approval_file = Path(approval_path).expanduser().resolve()
    _check(audit_path.is_dir() and approval_file.is_file(), "Explicit passed audit and separate approval JSON are required")
    _check(approval_file.parent != audit_path, "Approval must be outside the audit directory")
    audit_json_path = audit_path / "audit.json"
    audit_manifest_path = audit_path / "artifact_manifest.json"
    audit = _read_json(audit_json_path)
    approval = _read_json(approval_file)
    manifest = _read_json(audit_manifest_path)
    _check(audit.get("status") == "passed" and audit.get("outcomes_computed") is False and audit.get("bootstrap_performed") is False, "Run requires a passed pre-outcome audit")
    for key in ("config_file_sha256", "canonical_config_sha256"):
        _check(audit.get(key) == config[key], f"Audit {key} differs from current config")
    _check(set(manifest.get("files", {})) == {"audit.json", "audit_source.json", "environment.json"}, "Audit artifact registry is invalid")
    for name, expected in manifest["files"].items():
        _check(_is_sha256(expected) and _sha256(audit_path / name) == expected, f"Audit artifact hash mismatch: {name}")
    registry = audit.get("input_hashes")
    _check(isinstance(registry, dict) and len(registry) == 25 and audit.get("input_hashes_sha256") == _canonical_hash(registry), "Audit scientific-input registry is invalid")
    current_source = _implementation_source(config)
    _check(audit.get("implementation_source_sha256") == current_source["source_sha256"], "Implementation changed after audit")
    required = {"status", "reviewer", "config_file_sha256", "canonical_config_sha256", "audit_json_sha256", "audit_artifact_manifest_sha256", "input_hashes_sha256", "implementation_source_sha256"}
    _check(required <= set(approval), "Approval lacks required reviewer/hash bindings")
    _check(approval["status"] == "approved" and isinstance(approval["reviewer"], str) and bool(approval["reviewer"].strip()), "Approval status/reviewer is invalid")
    bindings = {
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "audit_json_sha256": _sha256(audit_json_path),
        "audit_artifact_manifest_sha256": _sha256(audit_manifest_path),
        "input_hashes_sha256": audit["input_hashes_sha256"],
        "implementation_source_sha256": current_source["source_sha256"],
    }
    for key, expected in bindings.items():
        _check(approval[key] == expected, f"Approval binding mismatch: {key}")
    _verify_current_inputs(registry)
    return audit_path, audit, approval, bindings


def _risk_at_coverage(curve: dict[str, Any], target: float) -> dict[str, Any]:
    point = next((point for point in curve["points"][1:] if point["coverage"] >= target), None)
    _check(point is not None, "No complete tie-group boundary reaches requested coverage")
    return {key: value for key, value in point.items() if key != "action_ids"}


def _tie_descriptives(curve: dict[str, Any]) -> dict[str, Any]:
    sizes = [len(point["action_ids"]) for point in curve["points"][1:]]
    return {
        "support": curve["support"],
        "tie_groups": curve["tie_groups"],
        "maximum_tie_size": max(sizes),
        "actions_in_nontrivial_ties": int(sum(size for size in sizes if size > 1)),
        "nontrivial_tie_groups": int(sum(size > 1 for size in sizes)),
    }


def _finite_mean(values: np.ndarray) -> float:
    _check(np.isfinite(values).all(), "Cannot summarize non-finite saved metric values")
    return float(np.mean(values, dtype=np.float64))


def _invariant_metrics(data: dict[str, Any]) -> dict[str, Any]:
    clean = data["cohorts"] == "clean"
    eligible = data["cohorts"] != "between"
    labels = data["labels"]
    joint = data["ensemble_decisions"]
    binary = data["ensemble_binary_decisions"]
    metrics = {
        "clean": {
            "support": int(clean.sum()),
            "matches": len(set(data["match_ids"][clean].tolist())),
            "joint": classification_metrics(labels[clean], joint[clean], tuple(JOINT_LABELS)),
            "binary": classification_metrics(labels[clean] > 0, binary[clean], BINARY_LABELS),
            "candidate_nll": _finite_mean(data["candidate_nll"][clean]),
        },
        "overall_supervised": {"support": int(eligible.sum()), "matches": len(set(data["match_ids"][eligible].tolist())), "candidate_nll": _finite_mean(data["candidate_nll"][eligible])},
    }
    for cohort in ("severity_2", "severity_4"):
        rows = data["cohorts"] == cohort
        metrics[cohort] = {
            "support": int(rows.sum()),
            "matches": len(set(data["match_ids"][rows].tolist())),
            "candidate_nll": _finite_mean(data["candidate_nll"][rows]),
            "out_of_set_error": _finite_mean(data["out_of_set_error"][rows]),
            "out_of_set_probability_mass": _finite_mean(data["out_of_set_probability_mass"][rows]),
        }
    return metrics


def _metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for cohort in ("clean", "severity_2", "severity_4", "overall_supervised"):
        for key, value in metrics[cohort].items():
            if key in {"joint", "binary"}:
                for metric in ("support", "accuracy", "balanced_accuracy", "macro_f1"):
                    rows.append({"cohort": cohort, "kind": key, "metric": metric, "class_name": None, "value": value[metric]})
                for group, metric in (("per_class_recall", "recall"), ("per_class_f1", "f1"), ("class_support", "support"), ("predicted_class_support", "predicted_support")):
                    for label, item in value[group].items():
                        rows.append({"cohort": cohort, "kind": key, "metric": metric, "class_name": label, "value": item})
            else:
                rows.append({"cohort": cohort, "kind": None, "metric": key, "class_name": None, "value": value})
    return rows


def _confusion_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for kind in ("joint", "binary"):
        metric = metrics["clean"][kind]
        for actual, actual_label in enumerate(metric["labels"]):
            for predicted, predicted_label in enumerate(metric["labels"]):
                rows.append({"cohort": "clean", "kind": kind, "actual": actual_label, "predicted": predicted_label, "count": metric["confusion_matrix"][actual][predicted]})
    return rows


def _prediction_rows(data: dict[str, Any], scores: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for index, raw in enumerate(data["records"]):
        row = {key: raw[key] for key in ("action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label", "view_count", "view_ids", "candidate_set")}
        for column in PROBABILITY_COLUMNS:
            row[f"ensemble_{column}"] = float(data["ensemble_probabilities"][index, PROBABILITY_COLUMNS.index(column)])
        row.update({
            "ensemble_joint_prediction_index": int(data["ensemble_decisions"][index]),
            "ensemble_binary_prediction_index": int(data["ensemble_binary_decisions"][index]),
            "ensemble_joint_error": data["joint_error"][index] if math.isfinite(data["joint_error"][index]) else None,
            "ensemble_binary_error": data["binary_error"][index] if math.isfinite(data["binary_error"][index]) else None,
            "ensemble_out_of_set_error": data["out_of_set_error"][index] if math.isfinite(data["out_of_set_error"][index]) else None,
            "ensemble_candidate_nll": data["candidate_nll"][index] if math.isfinite(data["candidate_nll"][index]) else None,
        })
        for method in METHODS:
            row[f"{method}_uncertainty"] = float(scores[method][index])
        rows.append(row)
    return rows


def _risk_rows(curves: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for cohort in ("clean", "severity_2", "severity_4"):
        for method in METHODS:
            curve = curves[cohort][method]
            for point_index, point in enumerate(curve["points"]):
                rows.append({"cohort": cohort, "method": method, "support": curve["support"], "point_index": point_index, **point, "action_ids": json.dumps(point["action_ids"], separators=(",", ":")), "aurc": curve["aurc"]})
    return rows


def _write_report(path: Path, report: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR selective-ranking review\n\n")
        handle.write("Validation-only methodological evidence from frozen saved predictions. Secondary endpoints are descriptive and cannot override co-primary decisions.\n\n")
        handle.write("| co-primary ranking | observed delta | 97.5% percentile interval | decision |\n| --- | --- | --- | --- |\n")
        for method in ALTERNATIVES:
            primary = report["primary"][method]
            interval = primary["bootstrap"]
            handle.write(f"| {method} | {primary['delta']!r} | [{interval['lower']!r}, {interval['upper']!r}] | {primary['decision']} |\n")
        handle.write("\nComplete tie-group curves, operating boundaries, support/tie/view counts, bootstrap replicates, invariant classification/NLL metrics, and provenance are exported in the accompanying artifacts.\n")


def run_selective_ranking_review(config_path: str | Path, audit_dir: str | Path, approval_path: str | Path) -> list[Path]:
    config = load_selective_ranking_review_config(config_path)
    audit_path, audit, approval, bindings = _verify_approval(config, audit_dir, approval_path)
    output_dir = _new_output_dir(config, audit=False)
    registry = _preflight_inputs(config)
    _check(_canonical_hash(registry) == audit["input_hashes_sha256"], "Current scientific-input registry differs from approval")
    data, candidates = _load_review_data(config)
    synthetic = run_synthetic_checks()
    scores = compute_ensemble_scores(data, candidates)
    clean = data["cohorts"] == "clean"
    clean_errors = data["joint_error"][clean]
    _check(np.isfinite(clean_errors).all() and len(clean_errors) == 325, "Clean saved ensemble errors are incomplete")
    curves: dict[str, dict[str, Any]] = {}
    for cohort in ("clean", "severity_2", "severity_4"):
        rows = data["cohorts"] == cohort
        errors = data["joint_error"][rows] if cohort == "clean" else data["out_of_set_error"][rows]
        _check(np.isfinite(errors).all(), f"Saved {cohort} errors are incomplete")
        curves[cohort] = {method: tie_group_risk_coverage(errors, scores[method][rows], data["action_ids"][rows]) for method in METHODS}
    bootstrap = paired_match_cluster_bootstrap(
        clean_errors,
        {method: scores[method][clean] for method in METHODS},
        data["match_ids"][clean],
        data["action_ids"][clean],
        resamples=int(config["bootstrap"]["replicates"]),
        seed=int(config["bootstrap"]["seed"]),
    )
    _check(bootstrap["summary"]["status"] == "computed" and bootstrap["summary"]["valid_resamples"] == 10000, "Co-primary bootstrap is incomplete; analysis is INVALID")
    primary = {}
    for method in ALTERNATIVES:
        delta = float(curves["clean"][method]["aurc"] - curves["clean"]["maximum_confidence"]["aurc"])
        interval = bootstrap["summary"]["intervals"][method]
        if delta < 0.0 and interval["upper"] < 0.0:
            decision = "ACCEPT"
        elif delta > 0.0 and interval["lower"] > 0.0:
            decision = "REJECT"
        else:
            decision = "INCONCLUSIVE"
        primary[method] = {
            "hypothesis": config["experiment"]["hypotheses"][method],
            "alternative_aurc": curves["clean"][method]["aurc"],
            "maximum_confidence_aurc": curves["clean"]["maximum_confidence"]["aurc"],
            "delta": delta,
            "delta_definition": "alternative AURC minus maximum-confidence AURC",
            "bootstrap": interval,
            "decision": decision,
        }
    descriptive = {
        "secondary_override": False,
        "severity_2_4_candidate_out_of_set_aurcs": {cohort: {method: curves[cohort][method]["aurc"] for method in METHODS} for cohort in ("severity_2", "severity_4")},
        "clean_risk_at_first_boundary": {str(target): {method: _risk_at_coverage(curves["clean"][method], target) for method in METHODS} for target in (0.5, 0.8)},
        "ties": {cohort: {method: _tie_descriptives(curves[cohort][method]) for method in METHODS} for cohort in curves},
        "supports": data["supports"],
        "between": {"support": 15, "matches": 12, "correctness_metrics": None, "risk_coverage": None},
    }
    metrics = _invariant_metrics(data)
    source = _implementation_source(config)
    source.update({
        "scientific_probability_source": "Saved float64 ensemble and exhaustive candidate subset probabilities only",
        "checkpoint_replay_performed": False,
        "audit_directory": str(audit_path),
        **bindings,
    })
    report = {
        "format_version": 1,
        "experiment": config["experiment"],
        "status": "completed",
        "outcomes_computed": True,
        "scope": audit["scope"],
        "provenance": {
            "config_path": config["config_path"],
            "config_file_sha256": config["config_file_sha256"],
            "canonical_config_sha256": config["canonical_config_sha256"],
            "input_hashes": registry,
            "input_hashes_sha256": _canonical_hash(registry),
            "audit": {"path": str(audit_path), **bindings},
            "approval": {"path": str(Path(approval_path).expanduser().resolve()), "sha256": _sha256(approval_path), "record": approval},
            "implementation_source_sha256": source["source_sha256"],
            "synthetic_checks": synthetic,
        },
        "scores": config["scores"],
        "ranking": config["ranking"],
        "primary": primary,
        "bootstrap": bootstrap["summary"],
        "descriptive": descriptive,
        "invariant_metrics": metrics,
        "deterministic_repeat": config["reporting"]["deterministic_repeat"],
        "claim_limits": config["reporting"]["claim_limits"],
        "decision": {"co_primary": {method: primary[method]["decision"] for method in ALTERNATIVES}, "secondary_override": False, "test_unlocked": False, "calibration_unlocked": False, "promotion": False, "deployment_claim": False},
    }
    prediction_rows = _prediction_rows(data, scores)
    _write_csv(output_dir / "predictions.csv", list(prediction_rows[0]), prediction_rows)
    _write_csv(output_dir / "metrics.csv", ["cohort", "kind", "metric", "class_name", "value"], _metric_rows(metrics))
    _write_csv(output_dir / "confusion_matrices.csv", ["cohort", "kind", "actual", "predicted", "count"], _confusion_rows(metrics))
    _write_csv(output_dir / "risk_coverage.csv", ["cohort", "method", "support", "point_index", "coverage", "risk", "selected_count", "cumulative_errors", "uncertainty", "action_ids", "aurc"], _risk_rows(curves))
    _write_csv(output_dir / "primary_bootstrap.csv", list(bootstrap["replicates"][0]), bootstrap["replicates"])
    _write_json(output_dir / "replay_source.json", source)
    _write_json(output_dir / "environment.json", environment_info())
    _write_json(output_dir / "selective_ranking_review.json", report)
    _write_report(output_dir / "report.md", report)
    manifest = _write_artifact_manifest(output_dir)
    return [output_dir, output_dir / "selective_ranking_review.json", output_dir / "report.md", output_dir / "predictions.csv", output_dir / "primary_bootstrap.csv", manifest]

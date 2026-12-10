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
    load_and_validate_cache_provenance,
    load_boundary_cache,
    load_boundary_run,
    match_disjoint_split,
    match_partition_fingerprint,
    predict_boundary_cache,
    validate_boundary_cache_pair,
)
from .objectives import JOINT_LABELS
from .runtime import environment_info, new_run_id, source_provenance


BINARY_LABELS = ("No Offence", "Offence")
SANCTION_LABELS = ("No Card", "Yellow", "Red")
RULES = ("raw", "mapped_0_5", "mapped_fitted")
METHODS = ("candidate", "soft")
SEEDS = (42, 43, 44)
PROBABILITY_COLUMNS = (
    "p_no_offence",
    "p_offence_no_card",
    "p_offence_yellow",
    "p_offence_red",
)
CONTRASTS = {
    "primary_mapped_fitted_minus_mapped_0_5": ("mapped_0_5", "mapped_fitted"),
    "mapped_fitted_minus_raw": ("raw", "mapped_fitted"),
    "mapped_0_5_minus_raw": ("raw", "mapped_0_5"),
}
BOOTSTRAP_METRICS = (
    "clean_binary_no_offence_recall",
    "clean_binary_balanced_accuracy",
    "clean_binary_offence_recall",
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "severity_2_binary_offence_error",
    "severity_2_joint_out_of_set_error",
)
COVERAGE_POINTS = (0.5, 0.75, 0.9, 1.0)
PROBABILITY_TOLERANCE = 1e-12


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required JSON record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable JSON record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required YAML record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Unreadable YAML record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def _nested(record: dict[str, Any], *keys: str) -> Any:
    value: Any = record
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _strings(values: np.ndarray) -> list[str]:
    return [str(value) for value in values.tolist()]


def _cohort_names(cache: BoundaryCache) -> list[str]:
    return _strings(cache["cohort_names"])


def _cohort_mask(cache: BoundaryCache, name: str) -> np.ndarray:
    names = _cohort_names(cache)
    if name not in names:
        return np.zeros(len(cache), dtype=np.bool_)
    return cache["cohort_codes"] == names.index(name)


def _action_fingerprint(action_ids: np.ndarray) -> str:
    payload = json.dumps(sorted(_strings(action_ids)), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _mean(values: list[float | None]) -> float | None:
    defined = [float(value) for value in values if value is not None]
    return float(np.mean(np.asarray(defined, dtype=np.float64))) if defined else None


def _delta(after: float | None, before: float | None) -> float | None:
    return float(after - before) if after is not None and before is not None else None


def load_threshold_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    config["config_path"] = str(config_path)
    for section, key in (
        (None, "source_study"),
        ("data", "train_cache"),
        ("data", "validation_cache"),
    ):
        container = config if section is None else config.get(section, {})
        value = container.get(key)
        _check(isinstance(value, str) and bool(value), f"Missing configuration value {key}")
        container[key] = str((config_path.parent / value).resolve())
    _validate_preregistered_config(config)
    return config


def _validate_preregistered_config(config: dict[str, Any]) -> None:
    experiment = config.get("experiment", {})
    calibration = config.get("calibration", {})
    evaluation = config.get("evaluation", {})
    selective = config.get("selective_review", {})
    decisions = config.get("decision_rules", {})
    _check(experiment.get("id") == "boundaryvar-operating-thresholds", "Unexpected threshold experiment ID")
    _check(experiment.get("primary_method") == "candidate", "Candidate must be the primary method")
    _check(experiment.get("secondary_method") == "soft", "Soft must be the secondary method")
    _check(
        experiment.get("test_policy") == "No test features, predictions, or evaluation are permitted; passing does not automatically unlock test.",
        "The preregistered test lock must remain unchanged",
    )
    expected_runs = [(method, seed) for method in METHODS for seed in SEEDS]
    source_runs = config.get("source_runs")
    _check(isinstance(source_runs, list) and len(source_runs) == 6, "Exactly six source runs are required")
    observed = [(entry.get("method"), entry.get("seed")) for entry in source_runs]
    _check(observed == expected_runs, f"Source runs must be explicitly ordered as {expected_runs}")
    _check(len({entry.get("run_id") for entry in source_runs}) == 6, "Duplicate source run_id")
    _check(len({entry.get("run_dir") for entry in source_runs}) == 6, "Duplicate source run_dir")
    for entry in source_runs:
        _check(
            isinstance(entry.get("run_id"), str) and entry["run_id"]
            and isinstance(entry.get("run_dir"), str) and entry["run_dir"],
            "Every source run requires an explicit run_id and run_dir",
        )
    _check(config.get("data", {}).get("batch_size") == 64, "data.batch_size must remain 64")
    _check(calibration.get("split_seed") == 20260330, "calibration.split_seed must remain 20260330")
    _check(calibration.get("calibration_fraction") == 0.2, "calibration.calibration_fraction must remain 0.2")
    _check(calibration.get("cohort") == "clean", "Threshold calibration must be clean-only")
    _check(calibration.get("expected_actions") == 485, "Expected calibration support is 485 actions")
    _check(calibration.get("expected_matches") == 56, "Expected calibration support is 56 matches")
    _check(
        calibration.get("excluded_cohorts") == ["severity_2", "severity_4", "between"],
        "Calibration cohort exclusions differ from preregistration",
    )
    _check(
        calibration.get("candidate_thresholds") == [
            "0, 0.5, 1, nextafter(1, +infinity), and every midpoint between adjacent unique float64 calibration scores",
            "Equal scores must remain in the same prediction group",
        ],
        "The frozen candidate threshold grid must remain unchanged",
    )
    _check(calibration.get("labels") == "No Offence for joint label 0; Offence for joint labels 1-3", "Unexpected binary label policy")
    _check(calibration.get("score") == "Sum of the three raw offence joint probabilities", "Unexpected offence score")
    _check(calibration.get("prediction_rule") == "Offence when score >= threshold; No Offence otherwise", "Unexpected threshold prediction rule")
    _check(calibration.get("pooling") == "Fit one threshold per checkpoint; never pool seeds or methods", "Thresholds must not be pooled")
    _check(calibration.get("objective") == "Maximize action-equal binary balanced accuracy", "Unexpected threshold objective")
    _check(
        calibration.get("tie_break_order") == [
            "Smallest absolute distance from 0.5",
            "Greater calibration No Offence recall",
            "Greater numerical threshold",
        ],
        "The frozen threshold tie-break order must remain unchanged",
    )
    _check(
        calibration.get("freeze_before_validation") == "Fit, save, and hash all six threshold records before reading source validation predictions",
        "The freeze-before-validation requirement must remain unchanged",
    )
    _check(decisions.get("raw") == "Existing binary 0.5 rule and original four-way argmax", "Unexpected raw decision rule")
    _check(decisions.get("mapped_0_5") == "Coherent gate at 0.5; No Offence below the threshold, otherwise largest offence joint probability", "Unexpected mapped-0.5 decision rule")
    _check(decisions.get("mapped_fitted") == "The same coherent gate at the frozen fitted threshold", "Unexpected mapped-fitted decision rule")
    _check(decisions.get("primary_contrast") == "Mapped-fitted minus mapped-0.5 clean binary metrics", "Unexpected primary contrast")
    _check(evaluation.get("probability_invariance") == "Reproduce every source validation probability and eligible candidate NLL within 1e-12; unchanged NLL is an implementation invariant, not evidence of improved probabilities", "Unexpected probability-invariance requirement")
    _check(evaluation.get("bootstrap_seed") == 20261211, "bootstrap_seed must remain 20261211")
    _check(evaluation.get("bootstrap_resamples") == 5000, "bootstrap_resamples must remain 5000")
    _check(evaluation.get("bootstrap_method") == "Paired validation match-cluster percentile intervals; compute each seed delta then average three seed deltas; thresholds remain fixed and intervals exclude threshold-selection variability", "Unexpected bootstrap method")
    _check(selective.get("binary_confidence") == "Raw probability assigned to the emitted binary decision", "Unexpected binary confidence")
    _check(selective.get("joint_confidence") == "Raw probability assigned to the emitted gated-joint decision", "Unexpected joint confidence")
    _check(selective.get("secondary_confidence") == "Raw maximum joint probability", "Unexpected secondary confidence")
    _check(selective.get("ranking") == "Ascending uncertainty with ascending action_id as a deterministic, scientifically arbitrary tie-break", "Unexpected selective-review ranking")
    _check(selective.get("risk") == "Error among automatically decided actions; reviewed actions are removed rather than assumed corrected", "Unexpected selective-review risk")
    _check(selective.get("aurc") == "Mean risk at automatic-action counts 1 through N; zero-coverage risk is undefined", "Unexpected AURC definition")
    _check(selective.get("coverage_points") == list(COVERAGE_POINTS), "Selective-review coverage points must remain frozen")
    _check(selective.get("status") == "Descriptive only; no fitted review threshold, workload claim, or assumed reviewer accuracy", "Selective review is descriptive only")


def classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    _check(labels.shape == predictions.shape and labels.ndim == 1, "Labels and predictions must be matching vectors")
    _check(
        (not labels.size or (((labels >= 0) & (labels < len(class_names))).all()))
        and (not predictions.size or (((predictions >= 0) & (predictions < len(class_names))).all())),
        "Classification labels or predictions are out of range",
    )
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    if labels.size:
        np.add.at(matrix, (labels, predictions), 1)
    recalls: dict[str, float | None] = {}
    f1_values: dict[str, float | None] = {}
    supports: dict[str, int] = {}
    predicted_supports: dict[str, int] = {}
    for index, name in enumerate(class_names):
        support = int(matrix[index].sum())
        predicted_support = int(matrix[:, index].sum())
        true_positive = int(matrix[index, index])
        recalls[name] = float(true_positive / support) if support else None
        denominator = support + predicted_support
        f1_values[name] = float(2 * true_positive / denominator) if denominator else None
        supports[name] = support
        predicted_supports[name] = predicted_support
    defined_recalls = [value for value in recalls.values() if value is not None]
    defined_f1 = [value for value in f1_values.values() if value is not None]
    return {
        "labels": list(class_names),
        "support": int(labels.size),
        "class_support": supports,
        "predicted_class_support": predicted_supports,
        "accuracy": float(np.mean(labels == predictions)) if labels.size else None,
        "balanced_accuracy": float(np.mean(defined_recalls)) if defined_recalls else None,
        "macro_f1": float(np.mean(defined_f1)) if defined_f1 else None,
        "per_class_recall": recalls,
        "per_class_f1": f1_values,
        "confusion_matrix": matrix.tolist(),
        "zero_support_policy": "Recall is null at zero true support; F1 is null when true plus predicted support is zero; means use defined class values only",
    }


def fit_operating_threshold(scores: np.ndarray, binary_labels: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    scores = np.asarray(scores, dtype=np.float64)
    binary_labels = np.asarray(binary_labels, dtype=np.int64)
    _check(scores.ndim == 1 and scores.shape == binary_labels.shape and scores.size > 0, "Threshold fitting requires matching non-empty vectors")
    _check(np.isfinite(scores).all(), "Calibration scores must be finite")
    _check(((binary_labels == 0) | (binary_labels == 1)).all(), "Calibration labels must be binary")
    _check(set(binary_labels.tolist()) == {0, 1}, "Threshold fitting requires both binary classes")
    unique_scores = np.unique(scores)
    midpoints = unique_scores[:-1] + (unique_scores[1:] - unique_scores[:-1]) / np.float64(2.0)
    candidates = np.unique(
        np.concatenate(
            [
                np.asarray([0.0, 0.5, 1.0, np.nextafter(1.0, np.inf)], dtype=np.float64),
                midpoints,
            ]
        )
    )
    records = []
    for threshold in candidates:
        predictions = (scores >= threshold).astype(np.int64)
        metrics = classification_metrics(binary_labels, predictions, BINARY_LABELS)
        records.append(
            {
                "threshold": float(threshold),
                "threshold_hex": float(threshold).hex(),
                "balanced_accuracy": metrics["balanced_accuracy"],
                "no_offence_recall": metrics["per_class_recall"]["No Offence"],
                "offence_recall": metrics["per_class_recall"]["Offence"],
                "confusion_matrix": metrics["confusion_matrix"],
            }
        )
    ranked = sorted(
        enumerate(records),
        key=lambda item: (
            -item[1]["balanced_accuracy"],
            abs(item[1]["threshold"] - 0.5),
            -item[1]["no_offence_recall"],
            -item[1]["threshold"],
        ),
    )
    selected_index, selected = ranked[0]
    selected = {
        **selected,
        "candidate_index": selected_index,
        "objective": "maximize action-equal binary balanced accuracy",
        "tie_break_order": ["distance_from_0.5", "greater_no_offence_recall", "greater_numerical_threshold"],
        "equal_score_policy": "Offence is score >= threshold; midpoints keep adjacent unique scores in separate groups and equal scores together",
    }
    return selected, records


def _decisions(probabilities: np.ndarray, rule: str, fitted_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    _check(rule in RULES, f"Unknown decision rule: {rule}")
    scores = probabilities[:, 1:].sum(axis=1, dtype=np.float64)
    threshold = fitted_threshold if rule == "mapped_fitted" else 0.5
    binary = (scores >= threshold).astype(np.int64)
    if rule == "raw":
        joint = probabilities.argmax(axis=1).astype(np.int64)
    else:
        joint = np.where(binary == 0, 0, 1 + probabilities[:, 1:].argmax(axis=1)).astype(np.int64)
    return binary, joint


def _candidate_observations(cache: BoundaryCache, probabilities: np.ndarray) -> dict[str, np.ndarray]:
    count = len(cache)
    nll = np.full(count, np.nan, dtype=np.float64)
    out_of_set = np.full(count, np.nan, dtype=np.float64)
    out_of_set_mass = np.full(count, np.nan, dtype=np.float64)
    names = _cohort_names(cache)
    eligible = np.asarray(
        [
            names[int(cache["cohort_codes"][index])] != "between"
            and bool(cache["supervision_mask"][index])
            and bool(cache["joint_candidate_mask"][index].any())
            for index in range(count)
        ],
        dtype=np.bool_,
    )
    mass = np.sum(probabilities[eligible] * cache["joint_candidate_mask"][eligible], axis=1, dtype=np.float64)
    clipped = np.clip(mass, 1e-12, 1.0)
    nll[eligible] = -np.log(clipped)
    out_of_set_mass[eligible] = 1.0 - mass
    raw_predictions = probabilities[eligible].argmax(axis=1)
    out_of_set[eligible] = (~cache["joint_candidate_mask"][eligible][np.arange(len(raw_predictions)), raw_predictions]).astype(np.float64)
    return {"eligible": eligible, "nll": nll, "out_of_set_error": out_of_set, "out_of_set_probability_mass": out_of_set_mass}


def _finite_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def _probability_metrics(cache: BoundaryCache, observations: dict[str, np.ndarray]) -> dict[str, Any]:
    eligible = observations["eligible"]
    result: dict[str, Any] = {
        "invariant": "Raw uncalibrated candidate NLL and out-of-set mass are decision-rule independent",
        "candidate_nll_clip_mass": 1e-12,
    }
    for name in ("overall", "clean", "severity_2", "severity_4"):
        rows = eligible if name == "overall" else eligible & _cohort_mask(cache, name)
        result[name] = {
            "support": int(rows.sum()),
            "matches": len(set(_strings(cache["match_ids"][rows]))),
            "raw_joint_candidate_nll": _finite_mean(observations["nll"][rows]),
            "raw_out_of_set_error": _finite_mean(observations["out_of_set_error"][rows]),
            "raw_out_of_set_probability_mass": _finite_mean(observations["out_of_set_probability_mass"][rows]),
        }
    return result


def _evaluate_rule(
    cache: BoundaryCache,
    probabilities: np.ndarray,
    rule: str,
    fitted_threshold: float,
) -> dict[str, Any]:
    binary, joint = _decisions(probabilities, rule, fitted_threshold)
    clean = _cohort_mask(cache, "clean")
    clean_labels = cache["joint_labels"][clean]
    clean_binary_labels = (clean_labels > 0).astype(np.int64)
    conditional = clean & (cache["joint_labels"] > 0)
    conditional_predictions = probabilities[conditional, 1:].argmax(axis=1)
    result: dict[str, Any] = {
        "threshold": 0.5 if rule != "mapped_fitted" else float(fitted_threshold),
        "clean": {
            "support": int(clean.sum()),
            "matches": len(set(_strings(cache["match_ids"][clean]))),
            "binary": classification_metrics(clean_binary_labels, binary[clean], BINARY_LABELS),
            "joint": classification_metrics(clean_labels, joint[clean], tuple(JOINT_LABELS)),
            "conditional_sanction": classification_metrics(
                cache["joint_labels"][conditional] - 1,
                conditional_predictions,
                SANCTION_LABELS,
            ),
        },
    }
    for cohort in ("severity_2", "severity_4"):
        rows = _cohort_mask(cache, cohort) & cache["supervision_mask"] & cache["joint_candidate_mask"].any(axis=1)
        selected_joint = joint[rows]
        outside = ~cache["joint_candidate_mask"][rows][np.arange(len(selected_joint)), selected_joint]
        result[cohort] = {
            "support": int(rows.sum()),
            "matches": len(set(_strings(cache["match_ids"][rows]))),
            "binary_offence_error": _finite_mean((binary[rows] == 0).astype(np.float64)),
            "joint_out_of_set_error": _finite_mean(outside.astype(np.float64)),
            "joint_rule": "original four-way argmax" if rule == "raw" else "coherent offence gate then largest offence joint probability",
        }
    between = _cohort_mask(cache, "between")
    result["between"] = {
        "support": int(between.sum()),
        "matches": len(set(_strings(cache["match_ids"][between]))),
        "descriptive_mean_probabilities": {
            name: _finite_mean(probabilities[between, index]) for index, name in enumerate(JOINT_LABELS)
        },
        "descriptive_mean_offence_score": _finite_mean(probabilities[between, 1:].sum(axis=1, dtype=np.float64)),
        "correctness_metrics": "not defined; Between is descriptive only",
    }
    return result


def ranked_risk_coverage(
    risks: np.ndarray,
    confidences: np.ndarray,
    action_ids: np.ndarray,
    coverage_points: tuple[float, ...] = COVERAGE_POINTS,
) -> dict[str, Any]:
    risks = np.asarray(risks, dtype=np.float64)
    confidences = np.asarray(confidences, dtype=np.float64)
    action_ids = np.asarray(action_ids, dtype=np.str_)
    _check(risks.shape == confidences.shape == action_ids.shape and risks.ndim == 1, "Risk, confidence, and action IDs must be matching vectors")
    _check((not risks.size) or (np.isfinite(risks).all() and ((risks == 0) | (risks == 1)).all()), "Risks must be finite binary values")
    _check((not confidences.size) or np.isfinite(confidences).all(), "Confidences must be finite")
    _check(len(set(action_ids.tolist())) == len(action_ids), "Risk-coverage action IDs must be unique")
    count = len(risks)
    if not count:
        return {"support": 0, "ranks": np.asarray([], dtype=np.int64), "tie_group_sizes": np.asarray([], dtype=np.int64), "aurc": None, "points": []}
    order = np.lexsort((action_ids, 1.0 - confidences))
    ranks = np.empty(count, dtype=np.int64)
    ranks[order] = np.arange(1, count + 1)
    tie_group_sizes = np.ones(count, dtype=np.int64)
    for confidence in np.unique(confidences):
        group = np.flatnonzero(confidences == confidence)
        tie_group_sizes[group] = len(group)
    ordered_risks = risks[order]
    prefix_risks = np.cumsum(ordered_risks, dtype=np.float64) / np.arange(1, count + 1)
    points = []
    for coverage in coverage_points:
        automatic = min(count, max(1, int(math.ceil(coverage * count))))
        points.append(
            {
                "requested_coverage": float(coverage),
                "coverage": float(automatic / count),
                "automatic_actions": automatic,
                "reviewed_actions": count - automatic,
                "review_rate": float((count - automatic) / count),
                "risk": float(prefix_risks[automatic - 1]),
            }
        )
    return {
        "support": count,
        "ranks": ranks,
        "tie_group_sizes": tie_group_sizes,
        "aurc": float(np.mean(prefix_risks, dtype=np.float64)),
        "points": points,
        "ranking": "Ascending 1-confidence, then ascending action_id; exact confidence ties receive deterministic distinct ranks, not averaged ranks",
        "coverage_rounding": "ceil(requested_coverage * N), clipped to [1, N]",
        "aurc_definition": "Mean automatic-action risk for every prefix size 1 through N; zero-coverage risk is undefined",
    }


def _decision_and_risk_records(
    cache: BoundaryCache,
    probabilities: np.ndarray,
    observations: dict[str, np.ndarray],
    run: dict[str, Any],
    thresholds: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    decision_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    names = _cohort_names(cache)
    for rule in RULES:
        binary, joint = _decisions(probabilities, rule, thresholds[rule])
        binary_confidence = np.where(binary == 1, probabilities[:, 1:].sum(axis=1, dtype=np.float64), probabilities[:, 0])
        joint_confidence = probabilities[np.arange(len(cache)), joint]
        secondary_confidence = probabilities.max(axis=1)
        summaries[rule] = {}
        for cohort in ("clean", "severity_2", "severity_4", "between"):
            rows = np.flatnonzero(_cohort_mask(cache, cohort))
            decision_indices = rows.copy()
            action_ids = cache["action_ids"][rows].astype(np.str_)
            if cohort == "clean":
                binary_risks = (binary[rows] != (cache["joint_labels"][rows] > 0).astype(np.int64)).astype(np.float64)
                joint_risks = (joint[rows] != cache["joint_labels"][rows]).astype(np.float64)
            elif cohort in {"severity_2", "severity_4"}:
                eligible = cache["supervision_mask"][rows] & cache["joint_candidate_mask"][rows].any(axis=1)
                rows = rows[eligible]
                action_ids = cache["action_ids"][rows].astype(np.str_)
                binary_risks = (binary[rows] == 0).astype(np.float64)
                joint_risks = (~cache["joint_candidate_mask"][rows][np.arange(len(rows)), joint[rows]]).astype(np.float64)
            else:
                binary_risks = np.full(len(rows), np.nan, dtype=np.float64)
                joint_risks = np.full(len(rows), np.nan, dtype=np.float64)

            if cohort == "between":
                binary_curve = {"support": len(rows), "ranks": np.empty(0, dtype=np.int64), "tie_group_sizes": np.empty(0, dtype=np.int64), "aurc": None, "points": []}
                joint_curve = deepcopy(binary_curve)
                if len(rows):
                    for curve, confidence in ((binary_curve, binary_confidence[rows]), (joint_curve, joint_confidence[rows])):
                        ranked = ranked_risk_coverage(np.zeros(len(rows)), confidence, action_ids)
                        curve.update(ranks=ranked["ranks"], tie_group_sizes=ranked["tie_group_sizes"])
                        curve["points"] = [{**point, "risk": None} for point in ranked["points"]]
            else:
                binary_curve = ranked_risk_coverage(binary_risks, binary_confidence[rows], action_ids)
                joint_curve = ranked_risk_coverage(joint_risks, joint_confidence[rows], action_ids)
            rank_by_action = {
                str(action_id): (int(binary_curve["ranks"][position]), int(joint_curve["ranks"][position]))
                for position, action_id in enumerate(action_ids)
            }
            tie_by_action = {
                str(action_id): (int(binary_curve["tie_group_sizes"][position]), int(joint_curve["tie_group_sizes"][position]))
                for position, action_id in enumerate(action_ids)
            }
            for index in decision_indices:
                action_id = str(cache["action_ids"][index])
                candidate_set = ";".join(str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index]))
                action_ranks = rank_by_action.get(action_id, (None, None))
                action_ties = tie_by_action.get(action_id, (None, None))
                decision_rows.append(
                    {
                        "method": run["method"],
                        "seed": run["seed"],
                        "run_id": run["run_id"],
                        "decision_rule": rule,
                        "threshold": thresholds[rule],
                        "action_id": action_id,
                        "match_id": str(cache["match_ids"][index]),
                        "cohort": names[int(cache["cohort_codes"][index])],
                        "joint_label": int(cache["joint_labels"][index]),
                        "supervision_mask": bool(cache["supervision_mask"][index]),
                        "candidate_set": candidate_set,
                        **{column: float(probabilities[index, probability_index]) for probability_index, column in enumerate(PROBABILITY_COLUMNS)},
                        "offence_score": float(probabilities[index, 1:].sum(dtype=np.float64)),
                        "raw_candidate_nll": float(observations["nll"][index]) if observations["eligible"][index] else None,
                        "raw_out_of_set_error": float(observations["out_of_set_error"][index]) if observations["eligible"][index] else None,
                        "raw_out_of_set_probability_mass": float(observations["out_of_set_probability_mass"][index]) if observations["eligible"][index] else None,
                        "binary_prediction_index": int(binary[index]),
                        "binary_prediction": BINARY_LABELS[binary[index]],
                        "joint_prediction_index": int(joint[index]),
                        "joint_prediction": JOINT_LABELS[joint[index]],
                        "binary_confidence": float(binary_confidence[index]),
                        "joint_confidence": float(joint_confidence[index]),
                        "secondary_confidence_raw_max_joint": float(secondary_confidence[index]),
                        "binary_rank_within_cohort": action_ranks[0],
                        "joint_rank_within_cohort": action_ranks[1],
                        "binary_confidence_tie_group_size": action_ties[0],
                        "joint_confidence_tie_group_size": action_ties[1],
                    }
                )
            for kind, curve in (("binary", binary_curve), ("joint", joint_curve)):
                summaries[rule][f"{cohort}_{kind}"] = {
                    "support": len(rows),
                    "matches": len(set(_strings(cache["match_ids"][rows]))),
                    "aurc": curve["aurc"],
                    "risk": "undefined; Between review rates only" if cohort == "between" else "error among automatically decided actions; reviewed actions removed",
                    "points": curve["points"],
                }
                for point in curve["points"]:
                    risk_rows.append(
                        {
                            "method": run["method"],
                            "seed": run["seed"],
                            "run_id": run["run_id"],
                            "decision_rule": rule,
                            "cohort": cohort,
                            "risk_kind": kind,
                            "support": len(rows),
                            "requested_coverage": point["requested_coverage"],
                            "coverage": point["coverage"],
                            "automatic_actions": point["automatic_actions"],
                            "reviewed_actions": point["reviewed_actions"],
                            "review_rate": point["review_rate"],
                            "risk": point["risk"],
                            "aurc": curve["aurc"],
                        }
                    )
    return decision_rows, risk_rows, summaries


def _metric_values(metrics: dict[str, Any]) -> dict[str, float | None]:
    clean = metrics["clean"]
    values: dict[str, float | None] = {}
    for group_name, group in (("binary", clean["binary"]), ("joint", clean["joint"]), ("conditional_sanction", clean["conditional_sanction"])):
        values[f"clean_{group_name}_balanced_accuracy"] = group["balanced_accuracy"]
        values[f"clean_{group_name}_macro_f1"] = group["macro_f1"]
        for label, value in group["per_class_recall"].items():
            normalized = "_".join(label.lower().replace("-", " ").split())
            values[f"clean_{group_name}_{normalized}_recall"] = value
    for cohort in ("severity_2", "severity_4"):
        values[f"{cohort}_binary_offence_error"] = metrics[cohort]["binary_offence_error"]
        values[f"{cohort}_joint_out_of_set_error"] = metrics[cohort]["joint_out_of_set_error"]
    return values


def _public_cache(cache: BoundaryCache) -> dict[str, Any]:
    _check(cache.provenance is not None and cache.provenance_path is not None, "Cache provenance has not been loaded")
    return {
        "path": str(cache.path),
        "sha256": cache.sha256,
        "cache_id": str(cache["cache_id"].reshape(-1)[0]),
        "actions": len(cache),
        "embedding_shape": list(cache["embeddings"].shape),
        "action_fingerprint": _action_fingerprint(cache["action_ids"]),
        "match_fingerprint": match_partition_fingerprint(cache["match_ids"], np.ones(len(cache), dtype=np.bool_)),
        "split": cache.provenance["split"],
        "sidecar": {"path": str(cache.provenance_path), "sha256": cache.provenance_sha256},
        "complete": cache.provenance_complete,
        "partial": bool(cache.provenance.get("partial")),
        "smoke_cache": cache.smoke_cache,
        "missing_fields": cache.provenance_missing_fields,
        "extraction_compatibility": cache.extraction_compatibility,
    }


def _load_source_runs(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = Path(config["source_study"])
    study = _read_json(manifest_path)
    _check(study.get("status") == "completed" and bool(study.get("completed_at")), "Source study is incomplete")
    _check(study.get("test_evaluated") is False, "Source study must explicitly record test_evaluated=false")
    _check(study.get("smoke") is False and study.get("pipeline_validation_only") is False, "Smoke source study is refused")
    entries = study.get("runs")
    _check(isinstance(entries, list) and entries, "Source study has no runs")
    keys = [(entry.get("method"), entry.get("seed")) for entry in entries]
    _check(len(keys) == len(set(keys)), "Source study contains duplicate method/seed entries")
    run_ids = [entry.get("run_id") for entry in entries]
    _check(len(run_ids) == len(set(run_ids)), "Source study contains duplicate run IDs")
    by_key = {key: entry for key, entry in zip(keys, entries, strict=True)}
    runs = []
    for expected in config["source_runs"]:
        method, seed = expected["method"], expected["seed"]
        label = f"{method} seed={seed}"
        entry = by_key.get((method, seed))
        _check(entry is not None, f"Configured source run is absent from the study: {label}")
        _check(entry.get("status") == "completed" and entry.get("error") is None and bool(entry.get("completed_at")), f"{label}: source run is incomplete")
        _check(entry.get("smoke") is False and entry.get("pipeline_validation_only") is False, f"{label}: smoke source run is refused")
        _check(entry.get("run_id") == expected["run_id"], f"{label}: run_id differs between config and source study")
        smoke_flags = entry.get("smoke_flags")
        _check(isinstance(smoke_flags, dict) and smoke_flags.get("explicit_smoke") is False, f"{label}: invalid smoke flags")
        _check(all(smoke_flags.get(key) is None for key in ("limit", "epochs_override", "batch_size_override", "learning_rate_override")), f"{label}: smoke overrides are recorded")
        run_path = (Path(config["config_path"]).parent / expected["run_dir"]).resolve()
        _check(run_path.is_dir() and run_path.name == expected["run_id"], f"{label}: explicit run directory is missing or has the wrong run_id")
        record = _read_json(run_path / "run.json")
        resolved = _read_yaml(run_path / "resolved_config.yaml")
        source = _read_json(run_path / "source.json")
        split = _read_json(run_path / "split_summary.json")
        metadata = _read_json(run_path / "model_metadata.json")
        _check(record.get("run_id") == expected["run_id"], f"{label}: run.json run_id mismatch")
        _check(record.get("method") == resolved.get("method") == metadata.get("method") == method, f"{label}: method records disagree")
        _check(record.get("experiment") == f"boundaryvar-{method}", f"{label}: unexpected source experiment")
        _check(record.get("seed") == _nested(resolved, "training", "seed") == seed, f"{label}: seed records disagree")
        _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and not record.get("smoke_reasons"), f"{label}: run.json marks smoke")
        _check(record.get("test_evaluated") is False, f"{label}: run.json must explicitly record test_evaluated=false")
        _check(record.get("best_checkpoint_restored") is True and isinstance(record.get("best_epoch"), int) and not isinstance(record.get("best_epoch"), bool) and record["best_epoch"] >= 1, f"{label}: selected checkpoint was not restored")
        _check(record["best_epoch"] <= _nested(resolved, "training", "epochs"), f"{label}: best_epoch exceeds the training budget")
        _check(entry.get("best_epoch") == record["best_epoch"], f"{label}: best_epoch differs from source study")
        _check(_nested(resolved, "training", "smoke") is False and split.get("smoke") is False and split.get("limit") is None, f"{label}: smoke/limited config is refused")
        _check(split.get("train_provenance_complete") is True and split.get("validation_provenance_complete") is True, f"{label}: incomplete cache provenance")
        _check(split.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration was used for training/selection")
        _check(split.get("fit_match_overlap_with_calibration") == [], f"{label}: fit/calibration match overlap")
        _check(split.get("split_seed") == record.get("split_seed") == config["calibration"]["split_seed"], f"{label}: split seed mismatch")
        _check(split.get("calibration_fraction") == config["calibration"]["calibration_fraction"], f"{label}: calibration fraction mismatch")
        _check(split.get("training_seed_independent") is True, f"{label}: split is not training-seed independent")
        _check(_nested(resolved, "training", "class_weighting") in {None, "none"}, f"{label}: only frozen unweighted checkpoints are eligible")
        _check(metadata.get("architecture") == "BoundaryVARModel" and metadata.get("joint_classes") == JOINT_LABELS, f"{label}: unexpected model metadata")
        _check(metadata.get("checkpoint_format") == "safetensors" and metadata.get("selection") == "raw validation severity-2 joint candidate NLL", f"{label}: unexpected checkpoint format or selection rule")
        for key in ("input_dim", "hidden_dim", "dropout", "pooling"):
            _check(metadata.get(key) == _nested(resolved, "model", key), f"{label}: model/config mismatch for {key}")
        run_source = record.get("source")
        _check(isinstance(run_source, dict), f"{label}: run source provenance is missing")
        for key in ("source_config", "config_sha256", "code_revision"):
            _check(key in source and run_source.get(key) == source[key], f"{label}: source provenance mismatch for {key}")
        _check(_is_sha256(source.get("config_sha256")), f"{label}: invalid source config hash")
        _check(source.get("config_sha256") == _nested(study, "config", "sha256"), f"{label}: source config differs from source study")
        source_files = source.get("source_files_sha256")
        _check(isinstance(source_files, dict) and source_files and all(_is_sha256(value) for value in source_files.values()), f"{label}: source file hashes are incomplete")
        checkpoint_name = record.get("best_checkpoint")
        _check(isinstance(checkpoint_name, str) and checkpoint_name == metadata.get("checkpoint") and not Path(checkpoint_name).is_absolute() and ".." not in Path(checkpoint_name).parts, f"{label}: invalid selected checkpoint path")
        checkpoint = run_path / checkpoint_name
        prediction_path = run_path / "predictions.csv"
        _check(checkpoint.is_file() and prediction_path.is_file(), f"{label}: checkpoint or saved predictions are missing")
        source_hashes = {
            name: _sha256(path)
            for name, path in (
                ("run_json", run_path / "run.json"),
                ("resolved_config", run_path / "resolved_config.yaml"),
                ("source", run_path / "source.json"),
                ("split_summary", run_path / "split_summary.json"),
                ("model_metadata", run_path / "model_metadata.json"),
                ("checkpoint", checkpoint),
            )
        }
        runs.append(
            {
                "method": method,
                "seed": seed,
                "run_id": expected["run_id"],
                "run_path": str(run_path),
                "best_epoch": record["best_epoch"],
                "source": source,
                "resolved_config": resolved,
                "split_summary": split,
                "model_metadata": metadata,
                "caches": record.get("caches"),
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": source_hashes["checkpoint"],
                "prediction_path": str(prediction_path),
                "source_artifact_sha256_before": source_hashes,
            }
        )
    reference = runs[0]
    reference_config = deepcopy(reference["resolved_config"])
    reference_config["method"] = None
    reference_config["training"]["seed"] = None
    for run in runs[1:]:
        controlled_config = deepcopy(run["resolved_config"])
        controlled_config["method"] = None
        controlled_config["training"]["seed"] = None
        _check(controlled_config == reference_config, "Selected runs differ beyond method and training seed")
        _check(run["split_summary"]["train"] == reference["split_summary"]["train"], "Selected runs have different training/calibration support records")
        _check(run["split_summary"]["validation"] == reference["split_summary"]["validation"], "Selected runs have different validation support records")
        for key in ("fit_match_fingerprint", "calibration_match_fingerprint"):
            _check(_is_sha256(run["split_summary"].get(key)), "Missing split fingerprint")
            _check(run["split_summary"][key] == reference["split_summary"][key], "Selected checkpoints do not share the training split")
    study_record = {
        "path": str(manifest_path),
        "sha256": _sha256(manifest_path),
        "study_id": study.get("study_id"),
        "code_revision": _nested(study, "source", "code_revision"),
        "config_sha256": _nested(study, "config", "sha256"),
        "selected_run_count": 6,
        "test_evaluated": False,
        "smoke": False,
    }
    return study_record, runs


def _load_caches(config: dict[str, Any], runs: list[dict[str, Any]]) -> tuple[BoundaryCache, BoundaryCache]:
    train = load_boundary_cache(config["data"]["train_cache"])
    validation = load_boundary_cache(config["data"]["validation_cache"])
    load_and_validate_cache_provenance(train, "train")
    load_and_validate_cache_provenance(validation, "validation")
    validate_boundary_cache_pair(train, validation)
    _check(int(_cohort_mask(train, "clean").sum()) == 2340, "Expected 2,340 clean training actions")
    _check(int(_cohort_mask(validation, "clean").sum()) == 325, "Expected 325 clean validation actions")
    for split_name, cache in (("train", train), ("validation", validation)):
        _check(cache.provenance_complete and not cache.smoke_cache, f"{split_name} cache is partial, smoke, or incompletely documented")
        _check(str(cache["cache_id"].reshape(-1)[0]) == cache.provenance["cache_sha256"], f"{split_name} cache ID differs from sidecar")
        _check(cache.provenance.get("evaluation_performed") is False, f"{split_name} cache provenance does not establish feature-only extraction")
        for run in runs:
            recorded = run["caches"].get(split_name)
            _check(isinstance(recorded, dict), f"{run['method']} seed={run['seed']}: missing {split_name} cache provenance")
            _check(recorded.get("sha256") == cache.sha256, f"{run['method']} seed={run['seed']}: {split_name} cache SHA256 mismatch")
            _check(recorded.get("cache_id") == str(cache["cache_id"].reshape(-1)[0]), f"{run['method']} seed={run['seed']}: {split_name} cache ID mismatch")
            _check(recorded.get("complete") is True and recorded.get("partial") is False and recorded.get("smoke_cache") is False, f"{run['method']} seed={run['seed']}: incomplete source cache record")
            _check(recorded.get("sidecar", {}).get("sha256") == cache.provenance_sha256, f"{run['method']} seed={run['seed']}: cache sidecar SHA256 mismatch")
            _check(recorded.get("extraction_compatibility") == cache.extraction_compatibility, f"{run['method']} seed={run['seed']}: cache extraction provenance mismatch")
    return train, validation


def _calibration_rows(cache: BoundaryCache, config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    fit, calibration = match_disjoint_split(
        cache["match_ids"],
        int(config["calibration"]["split_seed"]),
        float(config["calibration"]["calibration_fraction"]),
    )
    clean = calibration & _cohort_mask(cache, "clean") & (cache["joint_labels"] >= 0)
    support = int(clean.sum())
    matches = len(set(_strings(cache["match_ids"][clean])))
    _check(support == config["calibration"]["expected_actions"], f"Expected 485 clean calibration actions, found {support}")
    _check(matches == config["calibration"]["expected_matches"], f"Expected 56 clean calibration matches, found {matches}")
    fingerprints = {
        "fit_match_fingerprint": match_partition_fingerprint(cache["match_ids"], fit),
        "calibration_match_fingerprint": match_partition_fingerprint(cache["match_ids"], calibration),
        "clean_calibration_match_fingerprint": match_partition_fingerprint(cache["match_ids"], clean),
        "clean_calibration_action_fingerprint": _action_fingerprint(cache["action_ids"][clean]),
    }
    for run_key in ("fit_match_fingerprint", "calibration_match_fingerprint"):
        _check(fingerprints[run_key] == config["_reference_split"][run_key], f"Recomputed {run_key} differs from source runs")
    summary = {
        "cohort": "clean",
        "actions": support,
        "matches": matches,
        "class_support": {
            "No Offence": int(np.sum(cache["joint_labels"][clean] == 0)),
            "Offence": int(np.sum(cache["joint_labels"][clean] > 0)),
        },
        "fit_actions_excluded": int(fit.sum()),
        "grey_and_between_calibration_actions_excluded": int((calibration & ~clean).sum()),
        **fingerprints,
    }
    return clean, summary


def _freeze_thresholds(
    output_dir: Path,
    config: dict[str, Any],
    runs: list[dict[str, Any]],
    train: BoundaryCache,
    calibration: np.ndarray,
    calibration_summary: dict[str, Any],
) -> dict[str, Any]:
    records = []
    for run in runs:
        _check(_sha256(run["checkpoint_path"]) == run["checkpoint_sha256"], f"Checkpoint changed before calibration: {run['run_id']}")
        model, metadata = load_boundary_run(run["run_path"])
        _check(metadata == run["model_metadata"], f"Model metadata changed during loading: {run['run_id']}")
        probabilities = predict_boundary_cache(model, train, int(config["data"]["batch_size"]))
        selected_probabilities = probabilities[calibration]
        labels = (train["joint_labels"][calibration] > 0).astype(np.int64)
        scores = selected_probabilities[:, 1:].sum(axis=1, dtype=np.float64)
        selected, candidates = fit_operating_threshold(scores, labels)
        run_dir = output_dir / "thresholds" / run["method"] / f"seed-{run['seed']}" / run["run_id"]
        run_dir.mkdir(parents=True, exist_ok=False)
        calibration_path = run_dir / "calibration.csv"
        calibration_rows = []
        for local_index, original_index in enumerate(np.flatnonzero(calibration)):
            calibration_rows.append(
                {
                    "action_id": str(train["action_ids"][original_index]),
                    "match_id": str(train["match_ids"][original_index]),
                    "joint_label": int(train["joint_labels"][original_index]),
                    "binary_label": int(labels[local_index]),
                    "offence_score": float(scores[local_index]),
                    **{column: float(selected_probabilities[local_index, probability_index]) for probability_index, column in enumerate(PROBABILITY_COLUMNS)},
                }
            )
        _write_csv(calibration_path, ["action_id", "match_id", "joint_label", "binary_label", "offence_score", *PROBABILITY_COLUMNS], calibration_rows)
        candidate_path = run_dir / "candidates.csv"
        candidate_rows = [{**candidate, "selected": candidate["threshold_hex"] == selected["threshold_hex"]} for candidate in candidates]
        _write_csv(candidate_path, ["threshold", "threshold_hex", "balanced_accuracy", "no_offence_recall", "offence_recall", "confusion_matrix", "selected"], candidate_rows)
        threshold_record = {
            "format_version": 1,
            "status": "frozen_before_validation_prediction_access",
            "method": run["method"],
            "seed": run["seed"],
            "run_id": run["run_id"],
            "run_dir": run["run_path"],
            "checkpoint": {"path": run["checkpoint_path"], "sha256": run["checkpoint_sha256"]},
            "train_cache": {"path": str(train.path), "sha256": train.sha256, "cache_id": str(train["cache_id"].reshape(-1)[0])},
            "calibration": calibration_summary,
            "selected": selected,
            "candidate_count": len(candidates),
            "candidate_file": {"path": str(candidate_path), "sha256": _sha256(candidate_path)},
            "calibration_file": {"path": str(calibration_path), "sha256": _sha256(calibration_path)},
            "validation_predictions_read": False,
            "test_evaluated": False,
        }
        threshold_path = run_dir / "threshold.json"
        _write_json(threshold_path, threshold_record)
        records.append(
            {
                "method": run["method"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "path": str(threshold_path),
                "sha256": _sha256(threshold_path),
                "threshold": selected["threshold"],
                "threshold_hex": selected["threshold_hex"],
                "candidate_count": len(candidates),
                "calibration_support": calibration_summary,
            }
        )
    freeze = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "frozen_at": _timestamp(),
        "status": "all_six_thresholds_saved_and_hashed_before_any_validation_prediction_read",
        "record_count": len(records),
        "records": records,
        "validation_predictions_read": False,
        "test_evaluated": False,
    }
    _check(len(records) == 6 and len({record["sha256"] for record in records}) == 6, "Threshold freeze is incomplete or duplicate")
    _write_json(output_dir / "threshold_freeze.json", freeze)
    return freeze


def _read_saved_predictions(path: Path, cache: BoundaryCache) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    required = {
        "action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label",
        "view_count", "view_ids", *PROBABILITY_COLUMNS, "candidate_set", "candidate_nll",
        "out_of_set_error", "out_of_set_probability_mass",
    }
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _check(reader.fieldnames is not None and not (required - set(reader.fieldnames)), f"Saved predictions lack required columns: {path}")
        for raw in reader:
            probabilities = np.asarray([float(raw[column]) for column in PROBABILITY_COLUMNS], dtype=np.float64)
            _check(np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all(), f"Invalid saved probability in {path}")
            _check(abs(float(probabilities.sum(dtype=np.float64)) - 1.0) <= 1e-9, f"Saved probabilities do not sum to one in {path}")
            rows.append({"raw": raw, "probabilities": probabilities})
    _check(len(rows) == len(cache), f"Saved prediction count differs from validation cache: {path}")
    names = _cohort_names(cache)
    for index, row in enumerate(rows):
        raw = row["raw"]
        location = f"{path}:{index + 2}"
        cohort = names[int(cache["cohort_codes"][index])]
        _check(raw["action_id"] == str(cache["action_ids"][index]) and raw["match_id"] == str(cache["match_ids"][index]), f"Action alignment mismatch at {location}")
        _check(raw["cohort"] == cohort and int(raw["joint_label"]) == int(cache["joint_labels"][index]) and int(raw["historical_label"]) == int(cache["historical_labels"][index]), f"Label/cohort alignment mismatch at {location}")
        _check(raw["supervision_mask"] == str(bool(cache["supervision_mask"][index])), f"Supervision alignment mismatch at {location}")
        valid_views = cache["view_mask"][index]
        _check(int(raw["view_count"]) == int(valid_views.sum()), f"View-count mismatch at {location}")
        _check(json.loads(raw["view_ids"]) == _strings(cache["view_ids"][index][valid_views]), f"View-ID mismatch at {location}")
        eligible = cohort != "between" and bool(cache["supervision_mask"][index]) and bool(cache["joint_candidate_mask"][index].any())
        expected_candidates = ";".join(str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])) if eligible else ""
        _check(raw["candidate_set"] == expected_candidates, f"Candidate-set mismatch at {location}")
        for field in ("candidate_nll", "out_of_set_error", "out_of_set_probability_mass"):
            if eligible:
                _check(raw[field].strip() != "" and math.isfinite(float(raw[field])), f"Eligible row lacks {field} at {location}")
                row[field] = float(raw[field])
            else:
                _check(raw[field].strip() == "", f"Ineligible row unexpectedly has {field} at {location}")
                row[field] = None
    return rows, {"path": str(path), "sha256": _sha256(path), "actions": len(rows)}


def _verify_probability_reproduction(
    run: dict[str, Any],
    cache: BoundaryCache,
    saved_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    _check(_sha256(run["checkpoint_path"]) == run["checkpoint_sha256"], f"Checkpoint changed before validation reproduction: {run['run_id']}")
    model, metadata = load_boundary_run(run["run_path"])
    _check(metadata == run["model_metadata"], f"Model metadata changed during validation loading: {run['run_id']}")
    reproduced = predict_boundary_cache(model, cache, int(config["data"]["batch_size"]))
    saved = np.stack([row["probabilities"] for row in saved_rows]).astype(np.float64, copy=False)
    _check(reproduced.shape == saved.shape == (len(cache), 4), "Validation probability shape mismatch")
    probability_errors = np.abs(saved - reproduced)
    max_probability_error = float(probability_errors.max())
    saved_observations = _candidate_observations(cache, saved)
    reproduced_observations = _candidate_observations(cache, reproduced)
    eligible = saved_observations["eligible"]
    recorded_nll = np.asarray([row["candidate_nll"] if row["candidate_nll"] is not None else np.nan for row in saved_rows], dtype=np.float64)
    saved_nll_error = float(np.max(np.abs(recorded_nll[eligible] - saved_observations["nll"][eligible])))
    reproduced_nll_error = float(np.max(np.abs(saved_observations["nll"][eligible] - reproduced_observations["nll"][eligible])))
    recorded_mass = np.asarray([row["out_of_set_probability_mass"] if row["out_of_set_probability_mass"] is not None else np.nan for row in saved_rows], dtype=np.float64)
    mass_error = float(np.max(np.abs(recorded_mass[eligible] - saved_observations["out_of_set_probability_mass"][eligible])))
    recorded_out = np.asarray([row["out_of_set_error"] if row["out_of_set_error"] is not None else np.nan for row in saved_rows], dtype=np.float64)
    out_error = float(np.max(np.abs(recorded_out[eligible] - saved_observations["out_of_set_error"][eligible])))
    passed = max(probability_errors.max(initial=0.0), saved_nll_error, reproduced_nll_error, mass_error, out_error) <= PROBABILITY_TOLERANCE
    _check(passed, f"Probability/candidate-NLL reproduction exceeds 1e-12 for {run['run_id']}")
    audit = {
        "status": "passed",
        "tolerance": PROBABILITY_TOLERANCE,
        "evaluation_uses": "saved source validation probabilities",
        "max_absolute_probability_error": max_probability_error,
        "max_absolute_recorded_vs_saved_candidate_nll_error": saved_nll_error,
        "max_absolute_saved_vs_reproduced_candidate_nll_error": reproduced_nll_error,
        "max_absolute_recorded_out_of_set_mass_error": mass_error,
        "max_absolute_recorded_out_of_set_error": out_error,
        "eligible_candidate_actions": int(eligible.sum()),
        "raw_candidate_nll_invariant": "Saved source NLL is used unchanged for every decision rule",
    }
    return saved, audit


def _paired_and_aggregate(run_results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    paired = []
    for result in run_results:
        for contrast, (baseline, comparison) in CONTRASTS.items():
            baseline_values = result["metric_values"][baseline]
            comparison_values = result["metric_values"][comparison]
            for metric in comparison_values:
                paired.append(
                    {
                        "method": result["method"],
                        "seed": result["seed"],
                        "run_id": result["run_id"],
                        "contrast": contrast,
                        "baseline_rule": baseline,
                        "comparison_rule": comparison,
                        "metric": metric,
                        "baseline": baseline_values[metric],
                        "comparison": comparison_values[metric],
                        "delta": _delta(comparison_values[metric], baseline_values[metric]),
                        "clean_support": result["metrics"][baseline]["clean"]["support"],
                        "severity_2_support": result["metrics"][baseline]["severity_2"]["support"],
                    }
                )
    aggregates = {}
    for method in METHODS:
        selected = [result for result in run_results if result["method"] == method]
        aggregates[method] = {
            "seed_count": len(selected),
            "seeds": [result["seed"] for result in selected],
            "thresholds": [result["threshold"] for result in selected],
            "rules": {
                rule: {
                    metric: _mean([result["metric_values"][rule][metric] for result in selected])
                    for metric in selected[0]["metric_values"][rule]
                }
                for rule in RULES
            },
            "probability_metrics": {
                cohort: {
                    metric: _mean([result["probability_metrics"][cohort][metric] for result in selected])
                    for metric in ("raw_joint_candidate_nll", "raw_out_of_set_error", "raw_out_of_set_probability_mass")
                }
                for cohort in ("overall", "clean", "severity_2", "severity_4")
            },
        }
    contrasts = {}
    for method in METHODS:
        contrasts[method] = {}
        for contrast in CONTRASTS:
            selected = [row for row in paired if row["method"] == method and row["contrast"] == contrast]
            contrasts[method][contrast] = {
                metric: _mean([row["delta"] for row in selected if row["metric"] == metric])
                for metric in dict.fromkeys(row["metric"] for row in selected)
            }
    return paired, aggregates, contrasts


def _cluster_statistics(cache: BoundaryCache, probabilities: np.ndarray, thresholds: dict[str, float], clean_matches: list[str], severity_matches: list[str]) -> dict[str, Any]:
    clean_index = {match: index for index, match in enumerate(clean_matches)}
    severity_index = {match: index for index, match in enumerate(severity_matches)}
    result = {}
    clean_rows = np.flatnonzero(_cohort_mask(cache, "clean"))
    severity_rows = np.flatnonzero(_cohort_mask(cache, "severity_2") & cache["supervision_mask"] & cache["joint_candidate_mask"].any(axis=1))
    for rule in RULES:
        binary, joint = _decisions(probabilities, rule, thresholds[rule])
        joint_matrix = np.zeros((len(clean_matches), 4, 4), dtype=np.int64)
        binary_matrix = np.zeros((len(clean_matches), 2, 2), dtype=np.int64)
        for index in clean_rows:
            cluster = clean_index[str(cache["match_ids"][index])]
            label = int(cache["joint_labels"][index])
            joint_matrix[cluster, label, joint[index]] += 1
            binary_matrix[cluster, int(label > 0), binary[index]] += 1
        severity_count = np.zeros(len(severity_matches), dtype=np.int64)
        severity_binary_error = np.zeros(len(severity_matches), dtype=np.float64)
        severity_joint_error = np.zeros(len(severity_matches), dtype=np.float64)
        for index in severity_rows:
            cluster = severity_index[str(cache["match_ids"][index])]
            severity_count[cluster] += 1
            severity_binary_error[cluster] += int(binary[index] == 0)
            severity_joint_error[cluster] += int(not cache["joint_candidate_mask"][index, joint[index]])
        result[rule] = {
            "joint": joint_matrix,
            "binary": binary_matrix,
            "severity_count": severity_count,
            "severity_binary_error": severity_binary_error,
            "severity_joint_error": severity_joint_error,
        }
    return result


def _resample_metrics(statistics: dict[str, Any], clean_multiplicities: np.ndarray, severity_multiplicities: np.ndarray) -> dict[str, float | None]:
    joint_matrix = np.tensordot(clean_multiplicities, statistics["joint"], axes=1)
    binary_matrix = np.tensordot(clean_multiplicities, statistics["binary"], axes=1)
    joint = _matrix_metrics(joint_matrix, tuple(JOINT_LABELS))
    binary = _matrix_metrics(binary_matrix, BINARY_LABELS)
    severity_count = int(severity_multiplicities @ statistics["severity_count"])
    return {
        "clean_binary_no_offence_recall": binary["per_class_recall"]["No Offence"],
        "clean_binary_balanced_accuracy": binary["balanced_accuracy"],
        "clean_binary_offence_recall": binary["per_class_recall"]["Offence"],
        "clean_joint_balanced_accuracy": joint["balanced_accuracy"],
        "clean_joint_macro_f1": joint["macro_f1"],
        "severity_2_binary_offence_error": float(severity_multiplicities @ statistics["severity_binary_error"] / severity_count) if severity_count else None,
        "severity_2_joint_out_of_set_error": float(severity_multiplicities @ statistics["severity_joint_error"] / severity_count) if severity_count else None,
    }


def _matrix_metrics(matrix: np.ndarray, labels: tuple[str, ...]) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.int64)
    expanded_labels = np.repeat(np.arange(len(labels)), matrix.sum(axis=1).astype(np.int64))
    expanded_predictions = np.concatenate([
        np.full(int(matrix[label, prediction]), prediction, dtype=np.int64)
        for label in range(len(labels))
        for prediction in range(len(labels))
    ])
    return classification_metrics(expanded_labels, expanded_predictions, labels)


def _match_cluster_bootstrap(
    cache: BoundaryCache,
    run_results: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    clean_matches = sorted(set(_strings(cache["match_ids"][_cohort_mask(cache, "clean")])))
    severity_matches = sorted(set(_strings(cache["match_ids"][_cohort_mask(cache, "severity_2") & cache["supervision_mask"] & cache["joint_candidate_mask"].any(axis=1)])))
    _check(clean_matches and severity_matches, "Match-cluster bootstrap requires clean and severity-2 matches")
    statistics = {
        (result["method"], result["seed"]): _cluster_statistics(
            cache,
            result["probabilities"],
            {"raw": 0.5, "mapped_0_5": 0.5, "mapped_fitted": result["threshold"]},
            clean_matches,
            severity_matches,
        )
        for result in run_results
    }
    replicates = {
        (method, contrast, metric): np.full(resamples, np.nan, dtype=np.float64)
        for method in METHODS
        for contrast in CONTRASTS
        for metric in BOOTSTRAP_METRICS
    }
    rng = np.random.default_rng(bootstrap_seed)
    for replicate in range(resamples):
        clean_draw = rng.integers(0, len(clean_matches), size=len(clean_matches))
        clean_multiplicities = np.bincount(clean_draw, minlength=len(clean_matches))
        severity_draw = rng.integers(0, len(severity_matches), size=len(severity_matches))
        severity_multiplicities = np.bincount(severity_draw, minlength=len(severity_matches))
        for method in METHODS:
            seed_values = []
            for seed in SEEDS:
                values = {
                    rule: _resample_metrics(statistics[(method, seed)][rule], clean_multiplicities, severity_multiplicities)
                    for rule in RULES
                }
                seed_values.append(values)
            for contrast, (baseline, comparison) in CONTRASTS.items():
                for metric in BOOTSTRAP_METRICS:
                    deltas = [_delta(values[comparison][metric], values[baseline][metric]) for values in seed_values]
                    if all(value is not None for value in deltas):
                        replicates[(method, contrast, metric)][replicate] = _mean(deltas)
    results = {}
    for method in METHODS:
        results[method] = {}
        for contrast in CONTRASTS:
            results[method][contrast] = {}
            for metric in BOOTSTRAP_METRICS:
                values = replicates[(method, contrast, metric)]
                valid = values[np.isfinite(values)]
                observed_deltas = [row["delta"] for row in paired if row["method"] == method and row["contrast"] == contrast and row["metric"] == metric]
                _check(len(observed_deltas) == len(SEEDS), "Every bootstrap contrast requires exactly three seed deltas")
                observed = _mean(observed_deltas) if all(value is not None for value in observed_deltas) else None
                record = {
                    "observed_mean_delta": observed,
                    "resamples": resamples,
                    "valid_resamples": int(valid.size),
                    "undefined_resamples": int(resamples - valid.size),
                    "matches": len(severity_matches) if metric.startswith("severity_2_") else len(clean_matches),
                    "status": "computed" if valid.size else "undefined",
                    "bootstrap_mean_delta": None,
                    "lower_95": None,
                    "upper_95": None,
                    "constant_distribution": None,
                }
                if valid.size:
                    lower, upper = np.percentile(valid, [2.5, 97.5])
                    record.update(
                        bootstrap_mean_delta=float(np.mean(valid)),
                        lower_95=float(lower),
                        upper_95=float(upper),
                        constant_distribution=bool(np.all(valid == valid[0])),
                    )
                results[method][contrast][metric] = record
    return {
        "method": "paired validation match-cluster percentile intervals",
        "interval": "95% percentile over valid replicates",
        "resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
        "seed_aggregation": "Compute each rule delta separately for each seed on each draw, then average the three seed deltas",
        "sampling": "Sample match IDs with replacement to the original cohort match count; include all actions with duplicate multiplicities. Clean and severity-2 draws are shared by every rule, method, and seed.",
        "threshold_selection_variability": "Excluded; all thresholds remain frozen",
        "zero_support_policy": "Undefined seed deltas are not zero-filled; valid and undefined replicate counts are exported",
        "results": results,
    }


def _promotion_decision(aggregates: dict[str, Any], run_results: list[dict[str, Any]], contrasts: dict[str, Any], bootstrap: dict[str, Any]) -> dict[str, Any]:
    candidate_runs = [result for result in run_results if result["method"] == "candidate"]
    primary = "primary_mapped_fitted_minus_mapped_0_5"
    candidate_contrasts = contrasts["candidate"][primary]
    candidate_bootstrap = bootstrap["results"]["candidate"][primary]
    interval = candidate_bootstrap["clean_binary_balanced_accuracy"]["lower_95"]
    checks = {
        "all_source_audits_passed": all(result["probability_reproduction"]["status"] == "passed" for result in run_results),
        "candidate_no_offence_recall_strictly_positive_every_seed": all(
            result["metric_values"]["mapped_fitted"]["clean_binary_no_offence_recall"] is not None
            and result["metric_values"]["mapped_fitted"]["clean_binary_no_offence_recall"] > 0
            for result in candidate_runs
        ),
        "mean_candidate_no_offence_recall_improves": candidate_contrasts["clean_binary_no_offence_recall"] is not None and candidate_contrasts["clean_binary_no_offence_recall"] > 0,
        "mean_candidate_binary_balanced_accuracy_improves": candidate_contrasts["clean_binary_balanced_accuracy"] is not None and candidate_contrasts["clean_binary_balanced_accuracy"] > 0,
        "candidate_binary_balanced_accuracy_interval_lower_strictly_positive": interval is not None and interval > 0,
        "mean_candidate_severity_2_binary_error_does_not_increase": candidate_contrasts["severity_2_binary_offence_error"] is not None and candidate_contrasts["severity_2_binary_offence_error"] <= 0,
    }
    binary_passed = all(checks.values())
    joint_checks = {
        "every_binary_candidate_requirement_passes": binary_passed,
        "mean_candidate_clean_joint_balanced_accuracy_does_not_decrease": candidate_contrasts["clean_joint_balanced_accuracy"] is not None and candidate_contrasts["clean_joint_balanced_accuracy"] >= 0,
        "mean_candidate_clean_joint_macro_f1_does_not_decrease": candidate_contrasts["clean_joint_macro_f1"] is not None and candidate_contrasts["clean_joint_macro_f1"] >= 0,
        "mean_candidate_severity_2_joint_out_of_set_error_does_not_increase": candidate_contrasts["severity_2_joint_out_of_set_error"] is not None and candidate_contrasts["severity_2_joint_out_of_set_error"] <= 0,
    }
    joint_passed = all(joint_checks.values())
    if not binary_passed:
        decision = "Reject thresholding as the clean-safety correction; soft cannot rescue the failed candidate arm."
    elif joint_passed:
        decision = "Binary and gated-joint gates pass; eligible for final-protocol review only, not automatic test unlocking or deployment."
    else:
        decision = "Binary gates pass but gated-joint gates fail; report only a narrow binary finding without promoting the gated joint rule."
    return {
        "primary_method": "candidate",
        "secondary_method": "soft_cannot_rescue_candidate",
        "binary_candidate_checks": checks,
        "binary_candidate_passed": binary_passed,
        "gated_joint_checks": joint_checks,
        "gated_joint_passed": joint_passed,
        "decision": decision,
        "test_unlocked": False,
        "test_evaluated": False,
    }


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.8g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(handle: Any, columns: list[str], rows: list[dict[str, Any]]) -> None:
    handle.write("| " + " | ".join(columns) + " |\n")
    handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(_display(row.get(column)) for column in columns) + " |\n")
    handle.write("\n")


def _write_markdown(path: Path, freeze: dict[str, Any], run_results: list[dict[str, Any]], aggregates: dict[str, Any], contrasts: dict[str, Any], bootstrap: dict[str, Any], promotion: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Pre-registered BoundaryVAR operating-threshold study\n\n")
        handle.write("**VALIDATION ONLY. Test features, predictions, options, and evaluation were not used. Candidate is primary; soft is secondary. Raw probabilities and candidate NLL are unchanged. Promotion means eligibility for final-protocol review only.**\n\n")
        handle.write("## Threshold freeze\n\n")
        handle.write(f"All six threshold records were saved and hashed at {freeze['frozen_at']} before any source validation prediction was read. Calibration is clean-only: 485 actions across 56 matches per checkpoint. Candidate thresholds include 0, 0.5, 1, nextafter(1, +infinity), and adjacent-unique-score midpoints.\n\n")
        _markdown_table(handle, ["method", "seed", "run_id", "threshold", "candidates", "record_sha256"], [{"method": row["method"], "seed": row["seed"], "run_id": row["run_id"], "threshold": row["threshold"], "candidates": row["candidate_count"], "record_sha256": row["sha256"]} for row in freeze["records"]])
        handle.write("## Probability invariance\n\n")
        _markdown_table(handle, ["method", "seed", "max_probability_error", "max_saved_reproduced_NLL_error", "status"], [{"method": result["method"], "seed": result["seed"], "max_probability_error": result["probability_reproduction"]["max_absolute_probability_error"], "max_saved_reproduced_NLL_error": result["probability_reproduction"]["max_absolute_saved_vs_reproduced_candidate_nll_error"], "status": result["probability_reproduction"]["status"]} for result in run_results])
        primary = "primary_mapped_fitted_minus_mapped_0_5"
        for method in METHODS:
            handle.write(f"## {method.capitalize()} ({'primary' if method == 'candidate' else 'secondary'})\n\n")
            rows = []
            for metric in aggregates[method]["rules"]["raw"]:
                rows.append({
                    "metric": metric,
                    "raw_mean": aggregates[method]["rules"]["raw"][metric],
                    "mapped_0.5_mean": aggregates[method]["rules"]["mapped_0_5"][metric],
                    "mapped_fitted_mean": aggregates[method]["rules"]["mapped_fitted"][metric],
                    "fitted_minus_0.5": contrasts[method][primary][metric],
                })
            _markdown_table(handle, ["metric", "raw_mean", "mapped_0.5_mean", "mapped_fitted_mean", "fitted_minus_0.5"], rows)
        handle.write("Full per-class supports and confusion matrices are preserved in aggregate.json and per_run_metrics.json. Conditional sanction metrics use the largest raw offence-sanction probability among true clean offences.\n\n")
        handle.write("## Raw probability metrics (invariant across decision rules)\n\n")
        rows = []
        for method in METHODS:
            for cohort, values in aggregates[method]["probability_metrics"].items():
                rows.append({"method": method, "cohort": cohort, "candidate_NLL": values["raw_joint_candidate_nll"], "out_of_set_error": values["raw_out_of_set_error"], "out_of_set_mass": values["raw_out_of_set_probability_mass"]})
        _markdown_table(handle, ["method", "cohort", "candidate_NLL", "out_of_set_error", "out_of_set_mass"], rows)
        handle.write("## Paired match-cluster intervals\n\n")
        handle.write(f"Percentile intervals use {bootstrap['resamples']} resamples with seed {bootstrap['bootstrap_seed']}; thresholds remain fixed. Each seed delta is computed before averaging three seeds. Undefined zero-support replicates are counted, not converted to zero.\n\n")
        rows = []
        for method in METHODS:
            for metric in BOOTSTRAP_METRICS:
                interval = bootstrap["results"][method][primary][metric]
                rows.append({"method": method, "metric": metric, "observed_mean_delta": interval["observed_mean_delta"], "lower_95": interval["lower_95"], "upper_95": interval["upper_95"], "valid_resamples": interval["valid_resamples"]})
        _markdown_table(handle, ["method", "metric", "observed_mean_delta", "lower_95", "upper_95", "valid_resamples"], rows)
        handle.write("## Promotion gates\n\n")
        for name, passed in promotion["binary_candidate_checks"].items():
            handle.write(f"- Binary: {name}: **{'PASS' if passed else 'FAIL'}**\n")
        for name, passed in promotion["gated_joint_checks"].items():
            handle.write(f"- Joint: {name}: **{'PASS' if passed else 'FAIL'}**\n")
        handle.write(f"\n{promotion['decision']}\n\n")
        handle.write("## Selective review\n\n")
        handle.write("Descriptive only. Binary and joint confidence are the raw probabilities assigned to their emitted decisions; secondary confidence is the raw maximum joint probability. Ranking is ascending uncertainty with ascending action_id for exact confidence ties. Reviewed actions are removed rather than assumed corrected. Between has probabilities and review rates only; its correctness risk and AURC are undefined. Full per-action ranks and all coverage points are in CSV.\n")


def _source_implementation(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package_dir = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package_dir / "boundary_training.py",
        package_dir / "boundary_model.py",
        package_dir / "objectives.py",
        package_dir / "runtime.py",
        package_dir.parents[1] / "experiments" / "run_threshold_study.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    return source


def _write_artifact_manifest(output_dir: Path) -> Path:
    path = output_dir / "artifact_manifest.json"
    files = sorted(item for item in output_dir.rglob("*") if item.is_file() and item != path)
    _write_json(path, {"format_version": 1, "files": {str(item.relative_to(output_dir)): _sha256(item) for item in files}})
    return path


def run_threshold_study(config_path: str | Path, output_root: str | Path | None = None) -> list[Path]:
    config = load_threshold_config(config_path)
    repository = Path(__file__).resolve().parents[2]
    artifacts = (repository / "artifacts").resolve()
    root = Path(output_root).expanduser().resolve() if output_root is not None else artifacts / "thresholds"
    try:
        root.relative_to(artifacts)
    except ValueError as error:
        raise ValueError(f"Threshold outputs must remain under ignored artifacts storage: {artifacts}") from error
    root.mkdir(parents=True, exist_ok=True)
    output_dir = root / f"{config['experiment']['id']}-{new_run_id()}"
    output_dir.mkdir(parents=False, exist_ok=False)
    started_at = _timestamp()
    _write_json(output_dir / "environment.json", environment_info())
    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    _write_json(output_dir / "implementation_source.json", _source_implementation(config))
    manifest = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "calibration_in_progress",
        "started_at": started_at,
        "completed_at": None,
        "thresholds_frozen_before_validation_predictions": False,
        "validation_predictions_read": False,
        "test_evaluated": False,
        "test_unlocked": False,
        "output_dir": str(output_dir),
    }
    _write_json(output_dir / "study_manifest.json", manifest)

    study, runs = _load_source_runs(config)
    train, validation = _load_caches(config, runs)
    config["_reference_split"] = runs[0]["split_summary"]
    calibration, calibration_summary = _calibration_rows(train, config)
    freeze = _freeze_thresholds(output_dir, config, runs, train, calibration, calibration_summary)
    manifest.update(status="thresholds_frozen", thresholds_frozen_before_validation_predictions=True)
    _write_json(output_dir / "study_manifest.json", manifest)

    run_results = []
    all_decision_rows = []
    all_risk_rows = []
    for run in runs:
        threshold_entry = next(record for record in freeze["records"] if record["run_id"] == run["run_id"])
        _check(_sha256(threshold_entry["path"]) == threshold_entry["sha256"], f"Frozen threshold record changed: {run['run_id']}")
        threshold_record = _read_json(threshold_entry["path"])
        threshold = float(threshold_record["selected"]["threshold"])
        saved_rows, prediction_provenance = _read_saved_predictions(Path(run["prediction_path"]), validation)
        if not manifest["validation_predictions_read"]:
            manifest["validation_predictions_read"] = True
            manifest["status"] = "validation_reproduction_in_progress"
            _write_json(output_dir / "study_manifest.json", manifest)
        probabilities, reproduction = _verify_probability_reproduction(run, validation, saved_rows, config)
        thresholds = {"raw": 0.5, "mapped_0_5": 0.5, "mapped_fitted": threshold}
        metrics = {rule: _evaluate_rule(validation, probabilities, rule, threshold) for rule in RULES}
        observations = _candidate_observations(validation, probabilities)
        eligible = observations["eligible"]
        for field in ("nll", "out_of_set_error", "out_of_set_probability_mass"):
            observations[field][eligible] = np.asarray([row["candidate_nll" if field == "nll" else field] for row in saved_rows], dtype=np.float64)[eligible]
        probability_metrics = _probability_metrics(validation, observations)
        decisions, risks, selective = _decision_and_risk_records(validation, probabilities, observations, run, thresholds)
        all_decision_rows.extend(decisions)
        all_risk_rows.extend(risks)
        run_results.append(
            {
                "method": run["method"],
                "seed": run["seed"],
                "run_id": run["run_id"],
                "run_dir": run["run_path"],
                "best_epoch": run["best_epoch"],
                "source": run["source"],
                "model_metadata": run["model_metadata"],
                "source_artifact_sha256": run["source_artifact_sha256_before"],
                "split_fingerprints": {
                    key: run["split_summary"][key]
                    for key in ("fit_match_fingerprint", "calibration_match_fingerprint")
                },
                "checkpoint": {"path": run["checkpoint_path"], "sha256": run["checkpoint_sha256"]},
                "prediction_file": prediction_provenance,
                "threshold": threshold,
                "threshold_record": {"path": threshold_entry["path"], "sha256": threshold_entry["sha256"]},
                "calibration_support": calibration_summary,
                "probability_reproduction": reproduction,
                "probability_metrics": probability_metrics,
                "metrics": metrics,
                "metric_values": {rule: _metric_values(metrics[rule]) for rule in RULES},
                "selective_review": selective,
                "probabilities": probabilities,
            }
        )

    for run in runs:
        result = next(result for result in run_results if result["run_id"] == run["run_id"])
        _check(_sha256(run["prediction_path"]) == result["prediction_file"]["sha256"], f"Source predictions were modified: {run['prediction_path']}")
        for name, path in (
            ("run_json", Path(run["run_path"]) / "run.json"),
            ("resolved_config", Path(run["run_path"]) / "resolved_config.yaml"),
            ("source", Path(run["run_path"]) / "source.json"),
            ("split_summary", Path(run["run_path"]) / "split_summary.json"),
            ("model_metadata", Path(run["run_path"]) / "model_metadata.json"),
            ("checkpoint", Path(run["checkpoint_path"])),
        ):
            _check(_sha256(path) == run["source_artifact_sha256_before"][name], f"Source run artifact was modified: {path}")
    _check(_sha256(train.path) == train.sha256 and _sha256(validation.path) == validation.sha256, "A feature cache changed during the study")

    paired, aggregates, contrasts = _paired_and_aggregate(run_results)
    bootstrap = _match_cluster_bootstrap(validation, run_results, paired, int(config["evaluation"]["bootstrap_resamples"]), int(config["evaluation"]["bootstrap_seed"]))
    promotion = _promotion_decision(aggregates, run_results, contrasts, bootstrap)
    public_runs = [{key: value for key, value in result.items() if key not in {"probabilities"}} for result in run_results]
    per_run_path = output_dir / "per_run_metrics.json"
    _write_json(per_run_path, {"format_version": 1, "runs": public_runs, "test_evaluated": False})
    decisions_path = output_dir / "validation_decisions.csv"
    _write_csv(decisions_path, list(all_decision_rows[0]), all_decision_rows)
    risk_path = output_dir / "risk_coverage.csv"
    _write_csv(risk_path, list(all_risk_rows[0]), all_risk_rows)
    paired_path = output_dir / "paired.csv"
    _write_csv(paired_path, list(paired[0]), paired)
    bootstrap_path = output_dir / "bootstrap.csv"
    bootstrap_rows = [
        {"method": method, "contrast": contrast, "metric": metric, "bootstrap_seed": bootstrap["bootstrap_seed"], **bootstrap["results"][method][contrast][metric]}
        for method in METHODS
        for contrast in CONTRASTS
        for metric in BOOTSTRAP_METRICS
    ]
    _write_csv(bootstrap_path, list(bootstrap_rows[0]), bootstrap_rows)
    aggregate = {
        "format_version": 1,
        "experiment": config["experiment"],
        "scope": {
            "label": "VALIDATION ONLY",
            "test_evaluated": False,
            "test_unlocked": False,
            "candidate_primary": True,
            "soft_secondary_cannot_rescue_candidate": True,
            "evaluation_probabilities": "saved source validation probabilities after independent checkpoint reproduction within 1e-12",
            "raw_candidate_nll": "unchanged decision-rule-independent invariant, not evidence of improved probabilities",
        },
        "source_study": study,
        "source_runs": public_runs,
        "caches": {"train": _public_cache(train), "validation": _public_cache(validation)},
        "calibration": calibration_summary,
        "threshold_freeze": freeze,
        "decision_rules": {
            "raw": "Binary offence score >= 0.5 and original four-way argmax",
            "mapped_0_5": "Coherent gate at 0.5; No Offence below, otherwise largest offence joint probability",
            "mapped_fitted": "Same coherent gate at the per-checkpoint frozen threshold",
        },
        "seed_aggregates": aggregates,
        "paired_contrasts": contrasts,
        "match_cluster_bootstrap": bootstrap,
        "promotion": promotion,
        "selective_review": {
            "status": config["selective_review"]["status"],
            "per_run_results": {f"{result['method']}/seed-{result['seed']}": result["selective_review"] for result in run_results},
            "ranking": config["selective_review"]["ranking"],
            "coverage_points": list(COVERAGE_POINTS),
        },
        "artifacts": {
            "per_run_metrics": per_run_path.name,
            "validation_decisions": decisions_path.name,
            "paired": paired_path.name,
            "bootstrap": bootstrap_path.name,
            "risk_coverage": risk_path.name,
        },
    }
    aggregate_path = output_dir / "aggregate.json"
    markdown_path = output_dir / "report.md"
    _write_json(aggregate_path, aggregate)
    _write_markdown(markdown_path, freeze, run_results, aggregates, contrasts, bootstrap, promotion)
    manifest.update(status="completed", completed_at=_timestamp(), thresholds_frozen_before_validation_predictions=True, validation_predictions_read=True, test_evaluated=False, test_unlocked=False)
    _write_json(output_dir / "study_manifest.json", manifest)
    artifact_manifest = _write_artifact_manifest(output_dir)
    return [output_dir, aggregate_path, markdown_path, decisions_path, paired_path, bootstrap_path, risk_path, artifact_manifest]

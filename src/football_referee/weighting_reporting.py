from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


METHODS = ("candidate", "soft", "hard", "clean_only")
SEEDS = (42, 43, 44)
DEFAULT_BOOTSTRAP_RESAMPLES = 5000
DEFAULT_BOOTSTRAP_SEED = 20261209
JOINT_LABELS = ("No Offence", "Offence - No Card", "Offence - Yellow", "Offence - Red")
BINARY_LABELS = ("No Offence", "Offence")
SANCTION_LABELS = ("No Card", "Yellow", "Red")
PROBABILITY_COLUMNS = ("p_no_offence", "p_offence_no_card", "p_offence_yellow", "p_offence_red")
BOOTSTRAP_METRICS = (
    "clean_binary_no_offence_recall",
    "clean_binary_balanced_accuracy",
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "severity_2_joint_candidate_nll",
    "severity_2_out_of_set_error",
)
METRICS = (
    *BOOTSTRAP_METRICS[:2],
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "clean_joint_no_offence_recall",
    "clean_joint_offence_no_card_recall",
    "clean_joint_offence_yellow_recall",
    "clean_joint_offence_red_recall",
    "clean_binary_offence_recall",
    "clean_conditional_no_card_recall",
    "clean_conditional_yellow_recall",
    "clean_conditional_red_recall",
    "severity_2_joint_candidate_nll",
    "severity_2_out_of_set_error",
)
METRIC_LABELS = {
    "clean_binary_no_offence_recall": "Clean binary No Offence recall (primary)",
    "clean_binary_balanced_accuracy": "Clean binary balanced accuracy (primary)",
    "clean_joint_balanced_accuracy": "Clean joint balanced accuracy",
    "clean_joint_macro_f1": "Clean joint macro F1",
    "clean_joint_no_offence_recall": "Clean joint No Offence recall",
    "clean_joint_offence_no_card_recall": "Clean joint Offence - No Card recall",
    "clean_joint_offence_yellow_recall": "Clean joint Offence - Yellow recall",
    "clean_joint_offence_red_recall": "Clean joint Offence - Red recall",
    "clean_binary_offence_recall": "Clean binary Offence recall",
    "clean_conditional_no_card_recall": "Conditional No Card recall",
    "clean_conditional_yellow_recall": "Conditional Yellow recall",
    "clean_conditional_red_recall": "Conditional Red recall",
    "severity_2_joint_candidate_nll": "Severity-2 joint candidate NLL",
    "severity_2_out_of_set_error": "Severity-2 out-of-set error",
}
PAIRED_CSV_COLUMNS = [
    "method",
    "seed",
    "metric",
    "unweighted",
    "weighted",
    "weighted_minus_unweighted",
    "clean_support",
    "clean_no_offence_support",
    "severity_2_support",
    "severity_2_matches",
    "unweighted_run_id",
    "weighted_run_id",
]
BOOTSTRAP_CSV_COLUMNS = [
    "method",
    "metric",
    "observed_mean_delta",
    "bootstrap_mean_delta",
    "lower_95",
    "upper_95",
    "resamples",
    "valid_resamples",
    "undefined_resamples",
    "constant_distribution",
    "bootstrap_seed",
    "matches",
    "actions_per_run_per_seed",
]
WEIGHTING_KEYS = {
    "class_weighting",
    "class_weighting_details",
    "binary_class_weighting",
    "binary_offence_weighting",
    "class_weights",
    "binary_weights",
    "binary_class_weights",
    "binary_offence_weights",
    "binary_offence_class_weights",
    "fit_counts",
    "class_counts",
    "binary_fit_counts",
    "fit_binary_counts",
    "fit_class_counts",
    "binary_fit_class_counts",
    "binary_offence_fit_counts",
}


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read_json(path: Path) -> dict[str, Any]:
    _check(path.is_file(), f"Required JSON record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Unreadable JSON record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    _check(path.is_file(), f"Required resolved config does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Unreadable resolved config {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _nested(record: dict[str, Any], *keys: str) -> Any:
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


def _finite_number(value: Any, name: str) -> float:
    _check(not isinstance(value, bool), f"{name} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be numeric: {value!r}") from error
    _check(math.isfinite(result), f"{name} must be finite: {value!r}")
    return result


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    _check(isinstance(value, int) and not isinstance(value, bool) and value >= minimum, f"{name} must be an integer >= {minimum}: {value!r}")
    return value


def _resolve_run_dir(entry: dict[str, Any], manifest_path: Path, study: dict[str, Any]) -> tuple[Path, bool]:
    recorded = entry.get("run_dir")
    _check(isinstance(recorded, str) and bool(recorded.strip()), "Manifest run has no explicit run_dir")
    recorded_path = Path(recorded).expanduser()
    if recorded_path.is_dir():
        return recorded_path.resolve(), False

    candidates: list[Path] = []
    study_dir_value = study.get("study_dir")
    if isinstance(study_dir_value, str) and study_dir_value:
        original_study = Path(study_dir_value).expanduser()
        try:
            relative = recorded_path.relative_to(original_study)
        except ValueError:
            relative = None
        if relative is not None:
            candidates.append(manifest_path.parent / relative)
    if not recorded_path.is_absolute():
        candidates.append(manifest_path.parent / recorded_path)
    study_id = study.get("study_id")
    if isinstance(study_id, str) and study_id in recorded_path.parts:
        index = recorded_path.parts.index(study_id)
        candidates.append(manifest_path.parent.joinpath(*recorded_path.parts[index + 1 :]))

    existing = []
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir() and resolved not in existing:
            existing.append(resolved)
    _check(len(existing) == 1, f"Recorded run_dir is missing or ambiguous after deterministic manifest relocation: {recorded}")
    return existing[0], True


def _setting_value(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("method", "name", "type"):
            if isinstance(value.get(key), str):
                return value[key]
    raise ValueError(f"Invalid class_weighting record: {value!r}")


def _class_weighting(record: dict[str, Any], resolved: dict[str, Any], split: dict[str, Any]) -> str:
    values = [
        _setting_value(_nested(resolved, "training", "class_weighting")),
        _setting_value(record.get("class_weighting")),
        _setting_value(_nested(record, "training", "class_weighting")),
        _setting_value(split.get("class_weighting")),
    ]
    specified = {value for value in values if value is not None}
    _check(len(specified) <= 1, f"Conflicting class_weighting records: {sorted(specified)}")
    return specified.pop() if specified else "none"


def _weighting_containers(record: dict[str, Any], split: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    result: list[tuple[str, dict[str, Any]]] = []
    for source_name, source in (("run.json", record), ("split_summary.json", split)):
        direct_keys = {
            "class_weights",
            "binary_weights",
            "binary_class_weights",
            "binary_offence_weights",
            "binary_offence_class_weights",
            "fit_counts",
            "class_counts",
            "binary_fit_counts",
            "fit_binary_counts",
            "fit_class_counts",
            "binary_fit_class_counts",
            "binary_offence_fit_counts",
        }
        if direct_keys & set(source):
            result.append((source_name, source))
        for key in ("class_weighting", "class_weighting_details", "binary_class_weighting", "binary_offence_weighting"):
            value = source.get(key)
            if isinstance(value, dict):
                result.append((f"{source_name}:{key}", value))
                nested = value.get("binary_offence")
                if isinstance(nested, dict):
                    result.append((f"{source_name}:{key}.binary_offence", nested))
    fit = _nested(split, "train", "fit")
    if isinstance(fit, dict) and WEIGHTING_KEYS & set(fit):
        result.append(("split_summary.json:train.fit", fit))
    return result


def _two_values(value: Any, name: str, counts: bool) -> list[int] | list[float]:
    if isinstance(value, dict):
        if "No Offence" in value or "Offence" in value:
            value = [value.get("No Offence"), value.get("Offence")]
        else:
            value = [value.get("0"), value.get("1")]
    _check(isinstance(value, (list, tuple)) and len(value) == 2, f"{name} must contain [No Offence, Offence]")
    if counts:
        return [_integer(item, name, minimum=1) for item in value]
    result = [_finite_number(item, name) for item in value]
    _check(all(item > 0 for item in result), f"{name} must be strictly positive")
    return result


def _binary_weighting_details(record: dict[str, Any], split: dict[str, Any]) -> dict[str, Any] | None:
    weights: list[tuple[str, list[float]]] = []
    counts: list[tuple[str, list[int]]] = []
    weight_sources = set()
    count_sources = set()
    for source_name, container in _weighting_containers(record, split):
        source = source_name.split(":", 1)[0]
        for key in ("binary_weights", "weights", "class_weights", "binary_class_weights", "binary_offence_weights", "binary_offence_class_weights"):
            if key in container:
                values = _two_values(container[key], f"{source_name} {key}", counts=False)
                weights.append((source_name, values))
                weight_sources.add(source)
                break
        for key in ("fit_counts", "binary_fit_counts", "class_counts", "fit_class_counts", "fit_binary_counts", "binary_fit_class_counts", "binary_offence_fit_counts"):
            if key in container:
                values = _two_values(container[key], f"{source_name} {key}", counts=True)
                counts.append((source_name, values))
                count_sources.add(source)
                break
    if not weights and not counts:
        return None
    _check(bool(weights) and bool(counts), "binary_offence weighting requires both binary weights and fit counts")
    expected_sources = {"run.json", "split_summary.json"}
    _check(weight_sources == expected_sources and count_sources == expected_sources, "binary weights and fit counts must each be recorded in both run.json and split_summary.json")
    _check(all(value == weights[0][1] for _, value in weights[1:]), f"Conflicting binary class weights: {weights}")
    _check(all(value == counts[0][1] for _, value in counts[1:]), f"Conflicting binary fit counts: {counts}")
    return {"labels": list(BINARY_LABELS), "weights": weights[0][1], "fit_counts": counts[0][1]}


def _comparison_config(resolved: dict[str, Any]) -> dict[str, Any]:
    training = resolved.get("training")
    model = resolved.get("model")
    data = resolved.get("data")
    _check(isinstance(training, dict) and isinstance(model, dict) and isinstance(data, dict), "Resolved config requires data, model, and training mappings")
    for key in ("input_dim", "hidden_dim", "dropout", "pooling"):
        _check(model.get(key) is not None, f"Resolved config is missing model.{key}")
    for key in ("epochs", "batch_size", "learning_rate", "weight_decay", "seed", "split_seed", "calibration_fraction", "deterministic", "smoke"):
        _check(training.get(key) is not None, f"Resolved config is missing training.{key}")
    for key in ("train_cache", "validation_cache"):
        _check(isinstance(data.get(key), str) and bool(data[key]), f"Resolved config is missing data.{key}")
    normalized_data = {key: value for key, value in data.items() if key not in {"train_cache", "validation_cache"}}
    normalized_training = {key: value for key, value in training.items() if key not in {"output_dir", "class_weighting"}}
    return {"data": normalized_data, "model": model, "training": normalized_training, "method": resolved.get("method")}


def _without_weighting(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_weighting(item) for key, item in value.items() if key not in WEIGHTING_KEYS}
    if isinstance(value, list):
        return [_without_weighting(item) for item in value]
    return value


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"Invalid {name}: {value!r}")


def _read_predictions(path: Path) -> dict[str, Any]:
    _check(path.is_file(), f"Required predictions file does not exist: {path}")
    required = {
        "action_id",
        "match_id",
        "cohort",
        "supervision_mask",
        "joint_label",
        "historical_label",
        "view_count",
        "view_ids",
        *PROBABILITY_COLUMNS,
        "candidate_set",
        "candidate_nll",
        "out_of_set_error",
    }
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        _check(not missing, f"{path} is missing columns: {sorted(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            location = f"{path}:{line_number}"
            action_id = raw["action_id"].strip()
            match_id = raw["match_id"].strip()
            _check(bool(action_id) and bool(match_id), f"Empty action_id or match_id at {location}")
            probabilities = [_finite_number(raw[column], f"{location} {column}") for column in PROBABILITY_COLUMNS]
            _check(all(0.0 <= value <= 1.0 for value in probabilities), f"Probability outside [0,1] at {location}")
            _check(math.isclose(sum(probabilities), 1.0, rel_tol=1e-6, abs_tol=1e-6), f"Joint probabilities do not sum to one at {location}")
            cohort = raw["cohort"].strip()
            _check(cohort in {"clean", "severity_2", "severity_4", "between"}, f"Unknown cohort at {location}: {cohort!r}")
            joint_label = _integer(int(raw["joint_label"]), f"{location} joint_label", minimum=-1) if raw["joint_label"].strip() else None
            _check(joint_label is not None and -1 <= joint_label <= 3, f"Invalid joint_label at {location}")
            if cohort == "clean":
                _check(joint_label >= 0, f"Clean row has no non-negative joint label at {location}")
            supervised = _parse_bool(raw["supervision_mask"], f"{location} supervision_mask")
            candidate_set = raw["candidate_set"].strip()
            candidate_nll = None
            out_of_set = None
            if cohort == "severity_2" and supervised and candidate_set:
                _check(bool(raw["candidate_nll"].strip()) and bool(raw["out_of_set_error"].strip()), f"Eligible severity-2 row lacks candidate metrics at {location}")
                candidate_nll = _finite_number(raw["candidate_nll"], f"{location} candidate_nll")
                _check(candidate_nll >= 0, f"Negative candidate_nll at {location}")
                out_of_set = _finite_number(raw["out_of_set_error"], f"{location} out_of_set_error")
                _check(out_of_set in {0.0, 1.0}, f"out_of_set_error must be 0 or 1 at {location}")
            rows.append(
                {
                    "action_id": action_id,
                    "match_id": match_id,
                    "cohort": cohort,
                    "joint_label": joint_label,
                    "probabilities": probabilities,
                    "candidate_nll": candidate_nll,
                    "out_of_set_error": out_of_set,
                    "static_signature": [
                        action_id,
                        match_id,
                        cohort,
                        raw["supervision_mask"].strip(),
                        raw["joint_label"].strip(),
                        raw["historical_label"].strip(),
                        raw["view_count"].strip(),
                        raw["view_ids"].strip(),
                        candidate_set,
                    ],
                }
            )
    _check(rows, f"No prediction rows in {path}")
    action_ids = [row["action_id"] for row in rows]
    _check(len(action_ids) == len(set(action_ids)), f"Duplicate action_id in {path}")
    signature = sorted((row["static_signature"] for row in rows), key=lambda value: value[0])
    return {"rows": rows, "signature": signature, "path": str(path)}


def _confusion(labels: list[int], predictions: list[int], class_count: int) -> np.ndarray:
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    for label, prediction in zip(labels, predictions, strict=True):
        matrix[label, prediction] += 1
    return matrix


def _classification_from_confusion(matrix: np.ndarray, labels: tuple[str, ...]) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.int64)
    _check(matrix.shape == (len(labels), len(labels)), "Confusion matrix has the wrong shape")
    supports = matrix.sum(axis=1)
    predicted_supports = matrix.sum(axis=0)
    true_positives = np.diag(matrix)
    recalls: dict[str, float | None] = {}
    f1_values: dict[str, float | None] = {}
    for index, label in enumerate(labels):
        support = int(supports[index])
        true_positive = int(true_positives[index])
        recalls[label] = float(true_positive / support) if support else None
        denominator = 2 * true_positive + int(predicted_supports[index]) - true_positive + support - true_positive
        f1_values[label] = float(2 * true_positive / denominator) if denominator else None
    defined_recalls = [value for value in recalls.values() if value is not None]
    defined_f1 = [value for value in f1_values.values() if value is not None]
    return {
        "labels": list(labels),
        "support": int(supports.sum()),
        "class_support": {label: int(supports[index]) for index, label in enumerate(labels)},
        "balanced_accuracy": float(np.mean(defined_recalls)) if defined_recalls else None,
        "macro_f1": float(np.mean(defined_f1)) if defined_f1 else None,
        "per_class_recall": recalls,
        "per_class_f1": f1_values,
        "confusion_matrix": matrix.tolist(),
    }


def _compute_prediction_metrics(predictions: dict[str, Any]) -> dict[str, Any]:
    rows = predictions["rows"]
    clean = [row for row in rows if row["cohort"] == "clean"]
    clean_labels = [row["joint_label"] for row in clean]
    clean_probabilities = [row["probabilities"] for row in clean]
    joint_predictions = [int(np.argmax(probabilities)) for probabilities in clean_probabilities]
    binary_labels = [int(label > 0) for label in clean_labels]
    binary_predictions = [int(sum(probabilities[1:]) >= 0.5) for probabilities in clean_probabilities]
    offence_rows = [index for index, label in enumerate(clean_labels) if label > 0]
    sanction_labels = [clean_labels[index] - 1 for index in offence_rows]
    sanction_predictions = [int(np.argmax(clean_probabilities[index][1:])) for index in offence_rows]
    joint = _classification_from_confusion(_confusion(clean_labels, joint_predictions, 4), JOINT_LABELS)
    binary = _classification_from_confusion(_confusion(binary_labels, binary_predictions, 2), BINARY_LABELS)
    conditional = _classification_from_confusion(_confusion(sanction_labels, sanction_predictions, 3), SANCTION_LABELS)
    severity = [row for row in rows if row["cohort"] == "severity_2" and row["candidate_nll"] is not None]
    severity_nll = float(np.mean([row["candidate_nll"] for row in severity], dtype=np.float64)) if severity else None
    out_of_set = float(np.mean([row["out_of_set_error"] for row in severity], dtype=np.float64)) if severity else None
    return {
        "clean": {
            "support": len(clean),
            "matches": len({row["match_id"] for row in clean}),
            "joint": joint,
            "binary_offence": binary,
            "conditional_sanction": conditional,
        },
        "severity_2": {
            "support": len(severity),
            "matches": len({row["match_id"] for row in severity}),
            "joint_candidate_nll": severity_nll,
            "out_of_set_error": out_of_set,
        },
    }


def _metric_values(metrics: dict[str, Any]) -> dict[str, float | None]:
    clean = metrics["clean"]
    joint = clean["joint"]
    binary = clean["binary_offence"]
    conditional = clean["conditional_sanction"]
    return {
        "clean_binary_no_offence_recall": binary["per_class_recall"]["No Offence"],
        "clean_binary_balanced_accuracy": binary["balanced_accuracy"],
        "clean_joint_balanced_accuracy": joint["balanced_accuracy"],
        "clean_joint_macro_f1": joint["macro_f1"],
        "clean_joint_no_offence_recall": joint["per_class_recall"]["No Offence"],
        "clean_joint_offence_no_card_recall": joint["per_class_recall"]["Offence - No Card"],
        "clean_joint_offence_yellow_recall": joint["per_class_recall"]["Offence - Yellow"],
        "clean_joint_offence_red_recall": joint["per_class_recall"]["Offence - Red"],
        "clean_binary_offence_recall": binary["per_class_recall"]["Offence"],
        "clean_conditional_no_card_recall": conditional["per_class_recall"]["No Card"],
        "clean_conditional_yellow_recall": conditional["per_class_recall"]["Yellow"],
        "clean_conditional_red_recall": conditional["per_class_recall"]["Red"],
        "severity_2_joint_candidate_nll": metrics["severity_2"]["joint_candidate_nll"],
        "severity_2_out_of_set_error": metrics["severity_2"]["out_of_set_error"],
    }


def _assert_close(observed: Any, recorded: Any, name: str) -> None:
    if observed is None or recorded is None:
        _check(observed is None and recorded is None, f"Prediction-derived and best_metrics values disagree for {name}")
        return
    _check(math.isclose(float(observed), float(recorded), rel_tol=1e-8, abs_tol=1e-8), f"Prediction-derived and best_metrics values disagree for {name}: {observed} != {recorded}")


def _verify_summary(metrics: dict[str, Any], best: dict[str, Any]) -> None:
    clean = best.get("clean")
    severity = best.get("primary_severity_2")
    _check(isinstance(clean, dict) and isinstance(severity, dict), "best_metrics.json lacks clean and primary_severity_2 records")
    _check(clean.get("support") == metrics["clean"]["support"], "Clean support differs between predictions and best_metrics.json")
    _check(severity.get("support") == metrics["severity_2"]["support"], "Severity-2 support differs between predictions and best_metrics.json")
    for name, observed_group, recorded_group in (
        ("joint", metrics["clean"]["joint"], clean.get("joint")),
        ("binary_offence", metrics["clean"]["binary_offence"], clean.get("binary_offence")),
        ("conditional_sanction", metrics["clean"]["conditional_sanction"], clean.get("conditional_sanction")),
    ):
        _check(isinstance(recorded_group, dict), f"best_metrics.json lacks clean.{name}")
        _check(observed_group["labels"] == recorded_group.get("labels"), f"Prediction and best_metrics label order differs for {name}")
        _check(observed_group["class_support"] == recorded_group.get("class_support"), f"Prediction and best_metrics class support differs for {name}")
        _check(observed_group["confusion_matrix"] == recorded_group.get("confusion_matrix"), f"Prediction and best_metrics confusion matrix differs for {name}")
        _assert_close(observed_group["balanced_accuracy"], recorded_group.get("balanced_accuracy"), f"clean {name} balanced accuracy")
        _assert_close(observed_group["macro_f1"], recorded_group.get("macro_f1"), f"clean {name} macro F1")
        for label, observed in observed_group["per_class_recall"].items():
            _assert_close(observed, _nested(recorded_group, "per_class_recall", label), f"clean {name} {label} recall")
    _assert_close(metrics["severity_2"]["joint_candidate_nll"], severity.get("joint_candidate_nll"), "severity-2 candidate NLL")
    _assert_close(metrics["severity_2"]["out_of_set_error"], severity.get("out_of_set_error"), "severity-2 out-of-set error")


def _validate_split_counts(split: dict[str, Any], predictions: dict[str, Any]) -> None:
    validation = split.get("validation")
    _check(isinstance(validation, dict), "split_summary.json lacks validation counts")
    rows = predictions["rows"]
    _check(validation.get("actions") == len(rows), "Prediction action count differs from split_summary validation count")
    _check(validation.get("matches") == len({row["match_id"] for row in rows}), "Prediction match count differs from split_summary validation count")
    cohorts = validation.get("cohorts")
    _check(isinstance(cohorts, dict), "split_summary.json lacks validation cohort counts")
    for cohort in ("clean", "severity_2", "severity_4", "between"):
        selected = [row for row in rows if row["cohort"] == cohort]
        record = cohorts.get(cohort)
        _check(isinstance(record, dict), f"split_summary.json lacks validation {cohort} counts")
        _check(record.get("actions") == len(selected), f"Prediction {cohort} action count differs from split_summary")
        _check(record.get("matches") == len({row["match_id"] for row in selected}), f"Prediction {cohort} match count differs from split_summary")


def _load_run(
    entry: dict[str, Any],
    manifest_path: Path,
    study: dict[str, Any],
    expected_weighting: str,
) -> dict[str, Any]:
    method = entry.get("method")
    seed = entry.get("seed")
    label = f"{study.get('study_id', manifest_path)} {method} seed={seed}"
    _check(entry.get("status") == "completed" and entry.get("error") is None, f"{label}: manifest run is not successfully completed")
    _check(entry.get("smoke") is False and entry.get("pipeline_validation_only") is False, f"{label}: smoke/pipeline run is not scientific validation evidence")
    smoke_flags = entry.get("smoke_flags")
    _check(isinstance(smoke_flags, dict), f"{label}: manifest run lacks smoke_flags")
    _check(smoke_flags.get("explicit_smoke") is False, f"{label}: explicit smoke flag is set")
    _check(all(smoke_flags.get(key) is None for key in ("limit", "epochs_override", "batch_size_override", "learning_rate_override")), f"{label}: smoke overrides are recorded")
    _check(isinstance(entry.get("completed_at"), str) and bool(entry["completed_at"]), f"{label}: manifest run lacks completed_at")

    run_path, relocated = _resolve_run_dir(entry, manifest_path, study)
    record = _read_json(run_path / "run.json")
    resolved = _read_yaml(run_path / "resolved_config.yaml")
    best = _read_json(run_path / "best_metrics.json")
    split = _read_json(run_path / "split_summary.json")
    source = _read_json(run_path / "source.json")
    metadata = _read_json(run_path / "model_metadata.json")
    _check(record.get("method") == method and resolved.get("method") == method and metadata.get("method") == method, f"{label}: method records disagree")
    _check(record.get("seed") == seed and _nested(resolved, "training", "seed") == seed, f"{label}: training seed records disagree")
    _check(record.get("run_id") and record.get("run_id") == entry.get("run_id"), f"{label}: run_id is absent or differs from the manifest")
    _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False, f"{label}: run.json marks smoke/pipeline validation")
    _check(record.get("test_evaluated") is False, f"{label}: run.json must explicitly record test_evaluated=false")
    _check(record.get("split", "validation") in {"validation", "valid"}, f"{label}: evaluation split is not validation")
    _check(_nested(resolved, "training", "smoke") is False and split.get("smoke") is False and split.get("limit") is None, f"{label}: config/split marks smoke or limited data")
    _check(split.get("train_provenance_complete") is True and split.get("validation_provenance_complete") is True, f"{label}: split provenance is incomplete")
    _check(split.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration partition was used for training/selection")
    _check(split.get("fit_match_overlap_with_calibration") == [], f"{label}: fit/calibration match overlap is non-empty or unrecorded")
    _check(split.get("split_seed") == _nested(resolved, "training", "split_seed") == record.get("split_seed"), f"{label}: split seed records disagree")
    _check(split.get("calibration_fraction") == _nested(resolved, "training", "calibration_fraction"), f"{label}: calibration fraction records disagree")
    _check(split.get("training_seed_independent") is True, f"{label}: split is not explicitly training-seed independent")
    fit_fingerprint = split.get("fit_match_fingerprint")
    calibration_fingerprint = split.get("calibration_match_fingerprint")
    _check(_is_sha256(fit_fingerprint) and _is_sha256(calibration_fingerprint), f"{label}: valid fit/calibration match fingerprints are required")

    best_epoch = _integer(record.get("best_epoch"), f"{label} best_epoch", minimum=1)
    _check(best_epoch <= _nested(resolved, "training", "epochs"), f"{label}: best_epoch exceeds training budget")
    _check(entry.get("best_epoch") == best_epoch, f"{label}: best_epoch differs from the manifest")
    _check(record.get("best_checkpoint_restored") is True, f"{label}: best checkpoint was not restored")
    checkpoint = record.get("best_checkpoint")
    _check(isinstance(checkpoint, str) and checkpoint and not Path(checkpoint).is_absolute() and ".." not in Path(checkpoint).parts, f"{label}: invalid best_checkpoint path")
    _check((run_path / checkpoint).is_file(), f"{label}: selected best checkpoint is missing: {checkpoint}")
    _check(record.get("metrics", {}).get("best") == best, f"{label}: run.json metrics.best differs from best_metrics.json")
    _check(record.get("split_summary") == split, f"{label}: run.json split_summary differs from split_summary.json")
    selection = best.get("selection")
    _check(isinstance(selection, dict), f"{label}: best checkpoint selection rule is missing")
    selection_rule = {key: selection.get(key) for key in ("metric", "direction", "calibrated")}
    _check(selection_rule == {"metric": "validation_severity_2_joint_candidate_nll", "direction": "minimize", "calibrated": False}, f"{label}: selection must minimize raw validation severity-2 joint candidate NLL")
    _assert_close(selection.get("value"), _nested(best, "primary_severity_2", "joint_candidate_nll"), f"{label} selection value")

    run_source = record.get("source")
    _check(isinstance(run_source, dict), f"{label}: run.json lacks source provenance")
    for key in ("source_config", "config_sha256", "code_revision"):
        _check(key in run_source and key in source and run_source[key] == source[key], f"{label}: source provenance missing or inconsistent for {key}")
    _check(isinstance(source.get("source_config"), str) and bool(source["source_config"]), f"{label}: source_config is missing")
    _check(_is_sha256(source.get("config_sha256")), f"{label}: valid source config SHA256 is required")
    source_files = source.get("source_files_sha256")
    _check(isinstance(source_files, dict) and source_files and all(_is_sha256(value) for value in source_files.values()), f"{label}: complete source file SHA256 records are required")
    for key in ("architecture", "input_dim", "hidden_dim", "dropout", "pooling", "joint_classes", "selection"):
        _check(metadata.get(key) is not None, f"{label}: model_metadata lacks {key}")
    for key in ("input_dim", "hidden_dim", "dropout", "pooling"):
        _check(metadata.get(key) == _nested(resolved, "model", key), f"{label}: model metadata and resolved config differ for {key}")
    _check(metadata.get("joint_classes") == list(JOINT_LABELS), f"{label}: unexpected joint class order")

    caches = record.get("caches")
    _check(isinstance(caches, dict), f"{label}: cache provenance is missing")
    cache_identities = {}
    for split_name in ("train", "validation"):
        cache = caches.get(split_name)
        source_cache = source.get(f"{split_name}_cache")
        manifest_cache = _nested(study, "caches", split_name)
        _check(isinstance(cache, dict) and cache == source_cache, f"{label}: run/source {split_name} cache provenance differs or is missing")
        for key in ("path", "sha256", "cache_id", "actions", "embedding_shape", "sidecar", "extraction_compatibility"):
            _check(cache.get(key) is not None, f"{label}: {split_name} cache lacks {key}")
        _check(_is_sha256(cache.get("sha256")), f"{label}: {split_name} cache has no valid SHA256")
        _check(cache.get("complete") is True and cache.get("partial") is False and cache.get("smoke_cache") is False, f"{label}: {split_name} cache is partial or incomplete")
        _check(cache.get("split") == split_name and cache.get("missing_fields") == [], f"{label}: {split_name} cache split/missing-field record is invalid")
        _check(isinstance(manifest_cache, dict) and manifest_cache.get("sha256") == cache["sha256"], f"{label}: manifest and run {split_name} cache SHA256 differ")
        sidecar = cache["sidecar"]
        _check(isinstance(sidecar, dict) and _is_sha256(sidecar.get("sha256")) and isinstance(sidecar.get("path"), str), f"{label}: {split_name} cache sidecar provenance is incomplete")
        extraction = cache["extraction_compatibility"]
        _check(isinstance(extraction, dict) and isinstance(extraction.get("backbone"), dict) and isinstance(extraction.get("transform"), dict) and isinstance(extraction.get("extraction_code_hashes"), dict), f"{label}: {split_name} extractor provenance is incomplete")
        cache_identities[split_name] = {"sha256": cache["sha256"], "cache_id": cache["cache_id"], "extractor": extraction}
    _check(cache_identities["train"]["extractor"] == cache_identities["validation"]["extractor"], f"{label}: train/validation extractor identities differ")
    _check(cache_identities["validation"]["sha256"] and _nested(resolved, "data", "validation_cache"), f"{label}: validation cache config is missing")

    weighting = _class_weighting(record, resolved, split)
    _check(weighting == expected_weighting, f"{label}: expected class_weighting={expected_weighting!r}, found {weighting!r}")
    _check(_nested(resolved, "training", "class_weighting") == expected_weighting or (expected_weighting == "none" and _nested(resolved, "training", "class_weighting") is None), f"{label}: resolved config does not explicitly establish the expected weighting")
    weighting_details = _binary_weighting_details(record, split)
    if expected_weighting in {"binary_offence", "binary_offence_component"}:
        _check(weighting_details is not None, f"{label}: binary offence weights/fit counts are missing")
    else:
        _check(weighting_details is None, f"{label}: unweighted run unexpectedly records binary class weights")

    predictions = _read_predictions(run_path / "predictions.csv")
    _validate_split_counts(split, predictions)
    metrics = _compute_prediction_metrics(predictions)
    _verify_summary(metrics, best)
    comparison_config = _comparison_config(resolved)
    return {
        "method": method,
        "seed": seed,
        "run_id": record["run_id"],
        "run_path": str(run_path),
        "recorded_run_dir": entry["run_dir"],
        "path_relocated": relocated,
        "best_epoch": best_epoch,
        "class_weighting": weighting,
        "weighting_details": weighting_details,
        "config_sha256": source["config_sha256"],
        "code_revision": source["code_revision"],
        "source_files_sha256": source_files,
        "comparison_config": comparison_config,
        "split_without_weighting": _without_weighting(split),
        "selection_rule": selection_rule,
        "caches": cache_identities,
        "fit_match_fingerprint": fit_fingerprint,
        "calibration_match_fingerprint": calibration_fingerprint,
        "predictions": predictions,
        "metrics": metrics,
        "metric_values": _metric_values(metrics),
    }


def _load_study(manifest_path_value: str | Path, expected_weighting: str) -> dict[str, Any]:
    manifest_path = Path(manifest_path_value).expanduser().resolve()
    study = _read_json(manifest_path)
    study_id = study.get("study_id")
    _check(isinstance(study_id, str) and bool(study_id), f"Study has no study_id: {manifest_path}")
    _check(study.get("status") == "completed" and study.get("completed_at"), f"{study_id}: study is not completed")
    _check(study.get("test_evaluated") is False, f"{study_id}: study must explicitly record test_evaluated=false")
    _check(study.get("smoke") is False and study.get("pipeline_validation_only") is False, f"{study_id}: smoke/pipeline study is not scientific evidence")
    _check(set(study.get("methods", [])) == set(METHODS) and len(study.get("methods", [])) == len(METHODS), f"{study_id}: methods must be exactly {list(METHODS)}")
    _check(set(study.get("seeds", [])) == set(SEEDS) and len(study.get("seeds", [])) == len(SEEDS), f"{study_id}: seeds must be exactly {list(SEEDS)}")
    entries = study.get("runs")
    _check(isinstance(entries, list) and len(entries) == len(METHODS) * len(SEEDS), f"{study_id}: manifest must explicitly record exactly 12 runs")
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for entry in entries:
        _check(isinstance(entry, dict), f"{study_id}: invalid run entry")
        key = (entry.get("method"), entry.get("seed"))
        grouped.setdefault(key, []).append(entry)
    expected_keys = {(method, seed) for method in METHODS for seed in SEEDS}
    _check(set(grouped) == expected_keys, f"{study_id}: missing or unexpected method/seed pairs: {sorted(expected_keys - set(grouped))}")
    runs = {}
    for key, matching in grouped.items():
        _check(len(matching) == 1, f"{study_id}: expected exactly one run for {key}, found {len(matching)}")
        runs[key] = _load_run(matching[0], manifest_path, study, expected_weighting)
    return {
        "study_id": study_id,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "class_weighting": expected_weighting,
        "source": study.get("source"),
        "runs": runs,
    }


def _audit_comparison(unweighted: dict[str, Any], weighted: dict[str, Any]) -> dict[str, Any]:
    all_runs = [run for study in (unweighted, weighted) for run in study["runs"].values()]
    reference = unweighted["runs"][(METHODS[0], SEEDS[0])]
    for run in all_runs[1:]:
        label = f"{run['method']} seed={run['seed']} {run['class_weighting']}"
        for factor in ("data", "model"):
            _check(run["comparison_config"][factor] == reference["comparison_config"][factor], f"Controlled {factor} config differs for {label}")
        training = {key: value for key, value in run["comparison_config"]["training"].items() if key != "seed"}
        reference_training = {key: value for key, value in reference["comparison_config"]["training"].items() if key != "seed"}
        _check(training == reference_training, f"Controlled optimization/split config differs for {label}")
        for split_name in ("train", "validation"):
            _check(run["caches"][split_name]["sha256"] == reference["caches"][split_name]["sha256"], f"{split_name} cache SHA256 differs for {label}")
            _check(run["caches"][split_name]["extractor"] == reference["caches"][split_name]["extractor"], f"{split_name} extractor identity differs for {label}")
        _check(run["fit_match_fingerprint"] == reference["fit_match_fingerprint"], f"Fit partition fingerprint differs for {label}")
        _check(run["calibration_match_fingerprint"] == reference["calibration_match_fingerprint"], f"Calibration partition fingerprint differs for {label}")
        _check(run["predictions"]["signature"] == reference["predictions"]["signature"], f"Validation action IDs/static prediction alignment differs for {label}")
        _check(run["selection_rule"] == reference["selection_rule"], f"Checkpoint selection rule differs for {label}")

    for method in METHODS:
        for seed in SEEDS:
            key = (method, seed)
            baseline = unweighted["runs"][key]
            weighted_run = weighted["runs"][key]
            _check(baseline["comparison_config"] == weighted_run["comparison_config"], f"More than class weighting differs in resolved config for {method} seed={seed}")
            _check(baseline["split_without_weighting"] == weighted_run["split_without_weighting"], f"Non-weighting split records differ for {method} seed={seed}")

    weighted_details = {}
    for method in METHODS:
        method_details = [weighted["runs"][(method, seed)]["weighting_details"] for seed in SEEDS]
        _check(
            all(details == method_details[0] for details in method_details[1:]),
            f"Binary weights/fit counts differ across weighted seeds for {method}",
        )
        weighted_details[method] = method_details[0]
    clean = reference["metrics"]["clean"]
    severity = reference["metrics"]["severity_2"]
    _check(clean["support"] == 325, f"Expected clean validation support 325, found {clean['support']}")
    _check(clean["joint"]["class_support"]["No Offence"] == 34, f"Expected clean No Offence support 34, found {clean['joint']['class_support']['No Offence']}")
    _check(severity["support"] == 62 and severity["matches"] == 35, f"Expected severity-2 support 62 across 35 matches, found {severity['support']} across {severity['matches']}")
    for run in all_runs:
        values = run["metric_values"]
        for metric in METRICS:
            _check(values[metric] is not None, f"Undefined point metric {metric} for {run['method']} seed={run['seed']} {run['class_weighting']}")
    return {
        "status": "passed",
        "paired_runs": 12,
        "runs_per_study": 12,
        "methods": list(METHODS),
        "seeds": list(SEEDS),
        "completed_non_smoke_validation_runs": True,
        "test_evaluated": False,
        "controlled_factors": "Identical data, model, optimization budget, training seed, split seed, and checkpoint selection rule; only training.class_weighting differs within each pair",
        "train_cache_sha256": reference["caches"]["train"]["sha256"],
        "validation_cache_sha256": reference["caches"]["validation"]["sha256"],
        "fit_match_fingerprint": reference["fit_match_fingerprint"],
        "calibration_match_fingerprint": reference["calibration_match_fingerprint"],
        "prediction_alignment": "Identical action_id/match_id/cohort/labels/view/candidate-set signatures across all 24 runs",
        "selection_rule": reference["selection_rule"],
        "source_revision_policy": "Recorded per run; source revisions and source config hashes are provenance, not controlled-identical factors",
        "unweighted_code_revisions": sorted({str(run["code_revision"]) for run in unweighted["runs"].values()}),
        "weighted_code_revisions": sorted({str(run["code_revision"]) for run in weighted["runs"].values()}),
        "binary_weighting_by_method": weighted_details,
        "supports": {
            "clean_actions": clean["support"],
            "clean_matches": clean["matches"],
            "clean_no_offence": clean["joint"]["class_support"]["No Offence"],
            "clean_joint_class_support": clean["joint"]["class_support"],
            "clean_binary_class_support": clean["binary_offence"]["class_support"],
            "conditional_sanction_class_support": clean["conditional_sanction"]["class_support"],
            "severity_2_actions": severity["support"],
            "severity_2_matches": severity["matches"],
        },
        "zero_support_policy": "Recalls and F1 are null at zero support. Balanced accuracy and macro F1 average only defined per-class values; bootstrap valid/undefined counts are exported.",
    }


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _paired_results(unweighted: dict[str, Any], weighted: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs = []
    for method in METHODS:
        for seed in SEEDS:
            key = (method, seed)
            baseline = unweighted["runs"][key]
            weighted_run = weighted["runs"][key]
            values = {}
            for metric in METRICS:
                before = baseline["metric_values"][metric]
                after = weighted_run["metric_values"][metric]
                values[metric] = {"unweighted": before, "weighted": after, "weighted_minus_unweighted": after - before}
            pairs.append(
                {
                    "method": method,
                    "seed": seed,
                    "unweighted_run_id": baseline["run_id"],
                    "weighted_run_id": weighted_run["run_id"],
                    "unweighted_code_revision": baseline["code_revision"],
                    "weighted_code_revision": weighted_run["code_revision"],
                    "metrics": values,
                }
            )
    aggregates = {}
    for method in METHODS:
        selected = [pair for pair in pairs if pair["method"] == method]
        aggregates[method] = {
            "seed_count": 3,
            "seeds": list(SEEDS),
            "metrics": {
                metric: {
                    statistic: _mean([pair["metrics"][metric][statistic] for pair in selected])
                    for statistic in ("unweighted", "weighted", "weighted_minus_unweighted")
                }
                for metric in METRICS
            },
        }
    return pairs, aggregates


def _cluster_statistics(run: dict[str, Any], clean_matches: list[str], severity_matches: list[str]) -> dict[str, Any]:
    rows = run["predictions"]["rows"]
    clean_index = {match: index for index, match in enumerate(clean_matches)}
    severity_index = {match: index for index, match in enumerate(severity_matches)}
    joint = np.zeros((len(clean_matches), 4, 4), dtype=np.int64)
    binary = np.zeros((len(clean_matches), 2, 2), dtype=np.int64)
    conditional = np.zeros((len(clean_matches), 3, 3), dtype=np.int64)
    severity_counts = np.zeros(len(severity_matches), dtype=np.int64)
    severity_nll = np.zeros(len(severity_matches), dtype=np.float64)
    severity_out = np.zeros(len(severity_matches), dtype=np.float64)
    for row in rows:
        if row["cohort"] == "clean":
            index = clean_index[row["match_id"]]
            label = row["joint_label"]
            probabilities = row["probabilities"]
            joint[index, label, int(np.argmax(probabilities))] += 1
            binary[index, int(label > 0), int(sum(probabilities[1:]) >= 0.5)] += 1
            if label > 0:
                conditional[index, label - 1, int(np.argmax(probabilities[1:]))] += 1
        elif row["cohort"] == "severity_2" and row["candidate_nll"] is not None:
            index = severity_index[row["match_id"]]
            severity_counts[index] += 1
            severity_nll[index] += row["candidate_nll"]
            severity_out[index] += row["out_of_set_error"]
    return {
        "joint": joint,
        "binary": binary,
        "conditional": conditional,
        "severity_counts": severity_counts,
        "severity_nll": severity_nll,
        "severity_out": severity_out,
    }


def _bootstrap_metric_values(
    joint: np.ndarray,
    binary: np.ndarray,
    severity_nll: float,
    severity_out: float,
    severity_count: int,
) -> dict[str, float | None]:
    joint_metrics = _classification_from_confusion(joint, JOINT_LABELS)
    binary_metrics = _classification_from_confusion(binary, BINARY_LABELS)
    return {
        "clean_binary_no_offence_recall": binary_metrics["per_class_recall"]["No Offence"],
        "clean_binary_balanced_accuracy": binary_metrics["balanced_accuracy"],
        "clean_joint_balanced_accuracy": joint_metrics["balanced_accuracy"],
        "clean_joint_macro_f1": joint_metrics["macro_f1"],
        "severity_2_joint_candidate_nll": severity_nll / severity_count if severity_count else None,
        "severity_2_out_of_set_error": severity_out / severity_count if severity_count else None,
    }


def _match_cluster_bootstrap(unweighted: dict[str, Any], weighted: dict[str, Any], resamples: int, bootstrap_seed: int) -> dict[str, Any]:
    _check(isinstance(resamples, int) and not isinstance(resamples, bool) and resamples > 0, "Bootstrap resamples must be a positive integer")
    reference = unweighted["runs"][(METHODS[0], SEEDS[0])]
    clean_matches = sorted({row["match_id"] for row in reference["predictions"]["rows"] if row["cohort"] == "clean"})
    severity_matches = sorted({row["match_id"] for row in reference["predictions"]["rows"] if row["cohort"] == "severity_2" and row["candidate_nll"] is not None})
    _check(clean_matches and severity_matches, "Match-cluster bootstrap requires non-empty clean and severity-2 match cohorts")
    statistics = {
        (study_name, method, seed): _cluster_statistics(study["runs"][(method, seed)], clean_matches, severity_matches)
        for study_name, study in (("unweighted", unweighted), ("weighted", weighted))
        for method in METHODS
        for seed in SEEDS
    }
    replicates = {(method, metric): np.full(resamples, np.nan, dtype=np.float64) for method in METHODS for metric in BOOTSTRAP_METRICS}
    rng = np.random.default_rng(bootstrap_seed)
    for replicate in range(resamples):
        clean_draw = rng.integers(0, len(clean_matches), size=len(clean_matches))
        clean_multiplicities = np.bincount(clean_draw, minlength=len(clean_matches))
        severity_draw = rng.integers(0, len(severity_matches), size=len(severity_matches))
        severity_multiplicities = np.bincount(severity_draw, minlength=len(severity_matches))
        for method in METHODS:
            seed_deltas = {metric: [] for metric in BOOTSTRAP_METRICS}
            for seed in SEEDS:
                values = {}
                for study_name in ("unweighted", "weighted"):
                    stats = statistics[(study_name, method, seed)]
                    joint = np.tensordot(clean_multiplicities, stats["joint"], axes=1)
                    binary = np.tensordot(clean_multiplicities, stats["binary"], axes=1)
                    severity_count = int(severity_multiplicities @ stats["severity_counts"])
                    severity_nll = float(severity_multiplicities @ stats["severity_nll"])
                    severity_out = float(severity_multiplicities @ stats["severity_out"])
                    values[study_name] = _bootstrap_metric_values(
                        joint,
                        binary,
                        severity_nll,
                        severity_out,
                        severity_count,
                    )
                for metric in BOOTSTRAP_METRICS:
                    before = values["unweighted"][metric]
                    after = values["weighted"][metric]
                    if before is not None and after is not None:
                        seed_deltas[metric].append(after - before)
            for metric in BOOTSTRAP_METRICS:
                if len(seed_deltas[metric]) == len(SEEDS):
                    replicates[(method, metric)][replicate] = _mean(seed_deltas[metric])

    results = {}
    for method in METHODS:
        results[method] = {}
        for metric in BOOTSTRAP_METRICS:
            observed = _mean([
                weighted["runs"][(method, seed)]["metric_values"][metric]
                - unweighted["runs"][(method, seed)]["metric_values"][metric]
                for seed in SEEDS
            ])
            values = replicates[(method, metric)]
            valid = values[np.isfinite(values)]
            result = {
                "observed_mean_delta": observed,
                "resamples": resamples,
                "valid_resamples": int(valid.size),
                "undefined_resamples": int(resamples - valid.size),
                "matches": len(severity_matches) if metric.startswith("severity_2_") else len(clean_matches),
                "actions_per_run_per_seed": 62 if metric.startswith("severity_2_") else 325,
                "status": "computed" if valid.size else "undefined",
                "bootstrap_mean_delta": None,
                "lower_95": None,
                "upper_95": None,
                "constant_distribution": None,
            }
            if valid.size:
                lower, upper = np.percentile(valid, [2.5, 97.5])
                result.update(
                    bootstrap_mean_delta=float(np.mean(valid)),
                    lower_95=float(lower),
                    upper_95=float(upper),
                    constant_distribution=bool(np.all(valid == valid[0])),
                )
            results[method][metric] = result
    return {
        "method": "paired match-cluster percentile bootstrap",
        "interval": "95% percentile over valid replicates",
        "resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
        "seed_aggregation": "Compute weighted-minus-unweighted separately for each seed on each draw, then average the three seed-level deltas",
        "sampling": "Within each replicate, sample match IDs with replacement to the original cohort match count and include all actions with duplicate multiplicities. Clean metrics share one 45-match draw and severity-2 metrics use a 35-match severity-2-cohort draw; each draw is shared by both arms, every method, and every seed.",
        "independence_note": "Seeds and actions within matches are not treated as independent replicates. Undefined zero-support replicates are counted, not silently treated as zero.",
        "results": results,
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(handle: Any, columns: list[str], rows: list[dict[str, Any]]) -> None:
    handle.write("| " + " | ".join(columns) + " |\n")
    handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(_display(row.get(column)) for column in columns) + " |\n")
    handle.write("\n")


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in run.items() if key not in {"predictions", "comparison_config", "split_without_weighting", "metric_values"}}


def write_weighting_comparison(
    unweighted_study: str | Path,
    weighted_study: str | Path,
    output_prefix: str | Path,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    weighted_mode: str = "binary_offence",
) -> list[Path]:
    _check(
        weighted_mode in {"binary_offence", "binary_offence_component"},
        "weighted_mode must be 'binary_offence' or 'binary_offence_component'",
    )
    unweighted = _load_study(unweighted_study, "none")
    weighted = _load_study(weighted_study, weighted_mode)
    audit = _audit_comparison(unweighted, weighted)
    pairs, aggregates = _paired_results(unweighted, weighted)
    bootstrap = _match_cluster_bootstrap(unweighted, weighted, resamples, bootstrap_seed)
    result = {
        "format_version": 1,
        "scope": {
            "label": "VALIDATION ONLY",
            "test_evaluation_performed": False,
            "test_evaluated_in_source_runs": False,
            "probabilities": "Raw uncalibrated joint probabilities from each selected best checkpoint",
            "claims": "Descriptive paired validation evidence only; no causal or production claims",
            "comparison": "Weighted minus unweighted; positive deltas are improvements for recalls, balanced accuracy, and macro F1, while negative deltas are improvements for NLL and error",
            "weighted_mode": weighted_mode,
            "weighting_application": (
                "binary offence loss only; conditional sanction loss unweighted"
                if weighted_mode == "binary_offence_component"
                else "whole joint loss"
            ),
        },
        "studies": {
            "unweighted": {key: value for key, value in unweighted.items() if key != "runs"},
            "weighted": {key: value for key, value in weighted.items() if key != "runs"},
        },
        "scientific_audit": audit,
        "runs": {
            "unweighted": {f"{method}/seed-{seed}": _public_run(unweighted["runs"][(method, seed)]) for method in METHODS for seed in SEEDS},
            "weighted": {f"{method}/seed-{seed}": _public_run(weighted["runs"][(method, seed)]) for method in METHODS for seed in SEEDS},
        },
        "paired_per_seed": pairs,
        "seed_aggregates": aggregates,
        "match_cluster_bootstrap": bootstrap,
    }

    prefix = Path(output_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{prefix}.json")
    markdown_path = Path(f"{prefix}.md")
    paired_path = Path(f"{prefix}.paired.csv")
    bootstrap_path = Path(f"{prefix}.bootstrap.csv")
    paired_rows = []
    supports = audit["supports"]
    for pair in pairs:
        for metric in METRICS:
            values = pair["metrics"][metric]
            paired_rows.append(
                {
                    "method": pair["method"],
                    "seed": pair["seed"],
                    "metric": metric,
                    **values,
                    "clean_support": supports["clean_actions"],
                    "clean_no_offence_support": supports["clean_no_offence"],
                    "severity_2_support": supports["severity_2_actions"],
                    "severity_2_matches": supports["severity_2_matches"],
                    "unweighted_run_id": pair["unweighted_run_id"],
                    "weighted_run_id": pair["weighted_run_id"],
                }
            )
    bootstrap_rows = []
    for method in METHODS:
        for metric in BOOTSTRAP_METRICS:
            bootstrap_rows.append({"method": method, "metric": metric, "resamples": resamples, "bootstrap_seed": bootstrap_seed, **bootstrap["results"][method][metric]})
    _write_csv(paired_path, PAIRED_CSV_COLUMNS, paired_rows)
    _write_csv(bootstrap_path, BOOTSTRAP_CSV_COLUMNS, bootstrap_rows)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with markdown_path.open("w", encoding="utf-8") as handle:
        comparison_title = (
            "Paired binary-offence-component class-weighting comparison"
            if weighted_mode == "binary_offence_component"
            else "Paired whole-joint class-weighting comparison"
        )
        handle.write(f"# {comparison_title}\n\n")
        handle.write("**VALIDATION ONLY. No test evaluation was performed. Raw uncalibrated probabilities are used. These are descriptive validation results, not causal or production claims.**\n\n")
        handle.write("All 12 method/seed pairs passed the completed-run, non-smoke, provenance, cache, fit/calibration, split, selection-rule, and prediction-alignment audits. Source revisions are recorded in JSON and are not required to be identical.\n\n")
        handle.write("## Supports\n\n")
        _markdown_table(
            handle,
            ["cohort", "actions", "matches", "class supports"],
            [
                {"cohort": "Clean", "actions": supports["clean_actions"], "matches": supports["clean_matches"], "class supports": json.dumps(supports["clean_joint_class_support"])},
                {"cohort": "Severity 2", "actions": supports["severity_2_actions"], "matches": supports["severity_2_matches"], "class supports": "eligible supervised candidate rows"},
            ],
        )
        handle.write("## Mean across three seeds\n\n")
        handle.write("Values are weighted minus unweighted unless noted. Higher is better for recalls, balanced accuracy, and F1; lower is better for NLL and error.\n\n")
        for method in METHODS:
            handle.write(f"### {method}\n\n")
            rows = []
            for metric in METRICS:
                values = aggregates[method]["metrics"][metric]
                rows.append({"metric": METRIC_LABELS[metric], "unweighted mean": values["unweighted"], "weighted mean": values["weighted"], "delta mean": values["weighted_minus_unweighted"]})
            _markdown_table(handle, ["metric", "unweighted mean", "weighted mean", "delta mean"], rows)
        handle.write("## Per-seed deltas for bootstrapped metrics\n\n")
        rows = []
        for pair in pairs:
            row = {"method": pair["method"], "seed": pair["seed"]}
            row.update({metric: pair["metrics"][metric]["weighted_minus_unweighted"] for metric in BOOTSTRAP_METRICS})
            rows.append(row)
        _markdown_table(handle, ["method", "seed", *BOOTSTRAP_METRICS], rows)
        handle.write("## Paired match-cluster bootstrap\n\n")
        handle.write(f"{bootstrap['sampling']}\n\n{bootstrap['independence_note']}\n\n")
        rows = []
        for method in METHODS:
            for metric in BOOTSTRAP_METRICS:
                values = bootstrap["results"][method][metric]
                rows.append({"method": method, "metric": metric, "observed delta": values["observed_mean_delta"], "lower 95": values["lower_95"], "upper 95": values["upper_95"], "valid / total": f"{values['valid_resamples']} / {resamples}"})
        _markdown_table(handle, ["method", "metric", "observed delta", "lower 95", "upper 95", "valid / total"], rows)
        handle.write("Balanced accuracy and macro F1 average only classes with defined recall/F1 in a resample; zero-support per-class values remain undefined. Full confusion matrices and class supports are preserved in JSON.\n")
    return [json_path, markdown_path, paired_path, bootstrap_path]

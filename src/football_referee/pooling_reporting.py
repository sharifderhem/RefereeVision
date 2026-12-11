from __future__ import annotations

import csv
import hashlib
import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .boundary_model import BoundaryVARModel, load_boundary_checkpoint
from .boundary_training import (
    BoundaryCache,
    load_and_validate_cache_provenance,
    load_boundary_cache,
    load_boundary_run,
    predict_boundary_cache,
)
from .objectives import JOINT_LABELS
from .threshold_reporting import classification_metrics
from .weighting_reporting import _resolve_run_dir


POOLINGS = ("max", "mean")
METHODS = ("candidate", "soft")
SEEDS = (42, 43, 44)
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_RESAMPLES = 10000
PROTOCOL_CANONICAL_SHA256 = "a269e8c173bf90aed7ee759d2b3e20d7898a503da868fdd7dc2d81e10123b37f"
PROBABILITY_COLUMNS = ("p_no_offence", "p_offence_no_card", "p_offence_yellow", "p_offence_red")
BINARY_LABELS = ("No Offence", "Offence")
SANCTION_LABELS = ("No Card", "Yellow", "Red")
BOOTSTRAP_METRICS = (
    "clean_binary_no_offence_recall",
    "clean_joint_no_offence_recall",
    "clean_binary_balanced_accuracy",
    "clean_binary_offence_recall",
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "severity_2_joint_candidate_nll",
    "severity_2_binary_offence_error",
    "severity_2_joint_out_of_set_error",
)
METRIC_NAMES = (
    "clean_binary_no_offence_recall",
    "clean_binary_offence_recall",
    "clean_binary_balanced_accuracy",
    "clean_binary_macro_f1",
    "clean_joint_no_offence_recall",
    "clean_joint_offence_no_card_recall",
    "clean_joint_offence_yellow_recall",
    "clean_joint_offence_red_recall",
    "clean_joint_balanced_accuracy",
    "clean_joint_macro_f1",
    "clean_conditional_no_card_recall",
    "clean_conditional_yellow_recall",
    "clean_conditional_red_recall",
    "clean_conditional_balanced_accuracy",
    "clean_conditional_macro_f1",
    "clean_joint_nll",
    "clean_joint_multiclass_brier",
    "clean_joint_ece",
    "clean_joint_mce",
    "severity_2_joint_candidate_nll",
    "severity_2_out_of_set_probability_mass",
    "severity_2_binary_offence_error",
    "severity_2_joint_out_of_set_error",
    "severity_4_joint_candidate_nll",
    "severity_4_out_of_set_probability_mass",
    "severity_4_binary_offence_error",
    "severity_4_joint_out_of_set_error",
    "overall_supervised_joint_candidate_nll",
    "overall_supervised_out_of_set_probability_mass",
    "overall_supervised_binary_offence_error",
    "overall_supervised_joint_out_of_set_error",
    "between_mean_p_no_offence",
    "between_mean_p_offence_no_card",
    "between_mean_p_offence_yellow",
    "between_mean_p_offence_red",
    "between_mean_offence_probability",
)
CONTRASTS = {
    "candidate_mean_minus_max": {
        "baseline": ("max", "candidate"),
        "comparison": ("mean", "candidate"),
        "role": "primary",
    },
    "soft_mean_minus_max": {
        "baseline": ("max", "soft"),
        "comparison": ("mean", "soft"),
        "role": "secondary_cannot_rescue_candidate",
    },
    "max_candidate_minus_soft": {
        "baseline": ("max", "soft"),
        "comparison": ("max", "candidate"),
        "role": "secondary_replication",
    },
    "mean_candidate_minus_soft": {
        "baseline": ("mean", "soft"),
        "comparison": ("mean", "candidate"),
        "role": "secondary_replication",
    },
    "supervision_by_pooling_interaction": {
        "role": "descriptive_diagnostic",
        "definition": "(candidate mean-max) - (soft mean-max), within each seed",
    },
}
PAIRED_COLUMNS = [
    "contrast",
    "role",
    "seed",
    "metric",
    "baseline_pooling",
    "baseline_method",
    "comparison_pooling",
    "comparison_method",
    "baseline",
    "comparison",
    "delta",
    "mean_delta_over_seeds",
    "baseline_run_id",
    "comparison_run_id",
]
BOOTSTRAP_COLUMNS = [
    "contrast",
    "role",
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
    "gated_interval",
]
ARTIFACT_NAMES = (
    "pooling_report.json",
    "report.md",
    "paired.csv",
    "bootstrap.csv",
    "final_epoch_paired.csv",
    "final_epoch_bootstrap.csv",
)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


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


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _mean(values: list[float | None]) -> float | None:
    if not values or any(value is None or not math.isfinite(float(value)) for value in values):
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _delta(comparison: float | None, baseline: float | None) -> float | None:
    return float(comparison - baseline) if comparison is not None and baseline is not None else None


def _assert_close(observed: Any, recorded: Any, name: str, tolerance: float = 1e-8) -> None:
    if observed is None or recorded is None:
        _check(observed is None and recorded is None, f"Prediction-derived and recorded values disagree for {name}")
        return
    _check(
        math.isclose(float(observed), float(recorded), rel_tol=tolerance, abs_tol=tolerance),
        f"Prediction-derived and recorded values disagree for {name}: {observed} != {recorded}",
    )


def load_pooling_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    canonical_sha256 = hashlib.sha256(canonical).hexdigest()
    _check(
        canonical_sha256 == PROTOCOL_CANONICAL_SHA256,
        "The immutable pooling protocol content differs from the pre-registered configuration",
    )
    config["config_path"] = str(config_path)
    config["config_sha256"] = _sha256(config_path)
    config["canonical_protocol_sha256"] = canonical_sha256
    for section, key in (
        ("data", "train_cache"),
        ("data", "validation_cache"),
        ("reporting", "output_prefix"),
    ):
        value = _nested(config, section, key)
        _check(isinstance(value, str) and bool(value), f"Missing configuration value {section}.{key}")
        config[section][key] = str((config_path.parent / value).resolve())
    _check(config["experiment"]["id"] == "boundaryvar-pooling", "Unexpected pooling experiment ID")
    _check(config["experiment"]["status"] == "pre_registered", "The pooling protocol must remain pre-registered")
    _check(config["study"]["expected_new_runs"] == 12, "The frozen study requires exactly 12 fresh runs")
    _check(config["evaluation"]["bootstrap"]["seed"] == BOOTSTRAP_SEED, "Frozen bootstrap seed changed")
    _check(config["evaluation"]["bootstrap"]["resamples"] == BOOTSTRAP_RESAMPLES, "Frozen bootstrap count changed")
    _check(config["evaluation"]["bootstrap"]["required_valid_resamples_for_gated_intervals"] == BOOTSTRAP_RESAMPLES, "Gated intervals require all 10,000 resamples")
    _check(config["decision"]["soft_can_override_candidate"] is False, "Soft supervision cannot override candidate gates")
    _check(config["decision"]["passing_unlocks"] == "final_protocol_review_only", "Passing unlocks final-protocol review only")
    return config


def audit_masked_pooling(cache: BoundaryCache) -> dict[str, Any]:
    torch.manual_seed(7)
    model = BoundaryVARModel(input_dim=4, hidden_dim=5, dropout=0.0, pooling="mean").eval()
    embeddings = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [3.0, 1.0, 0.0, 2.0], [0.0, 0.0, 0.0, 0.0]]])
    mask = torch.tensor([[True, True, False]])
    with torch.inference_mode():
        output = model(embeddings, mask)
        manual = model.projection(embeddings)[0, :2].sum(dim=0) / 2
        _check(torch.equal(output.pooled_embeddings[0], manual), "Masked mean differs from the manual valid-view mean")
        changed = embeddings.clone()
        changed[0, 2] = torch.tensor([float("nan"), float("inf"), float("-inf"), float("nan")])
        nonfinite = model(changed, mask)
        for field in ("pooled_embeddings", "offence_logits", "sanction_logits"):
            _check(torch.equal(getattr(output, field), getattr(nonfinite, field)), f"Absent non-finite embeddings changed {field}")
        _check(torch.count_nonzero(nonfinite.per_view_offence_logits[~mask]) == 0, "Absent offence logits are not masked")
        _check(torch.count_nonzero(nonfinite.per_view_sanction_logits[~mask]) == 0, "Absent sanction logits are not masked")
        singleton_mask = torch.tensor([[True, False, False]])
        mean_single = model(changed, singleton_mask)
        max_model = BoundaryVARModel(input_dim=4, hidden_dim=5, dropout=0.0, pooling="max").eval()
        max_model.load_state_dict(model.state_dict())
        max_single = max_model(changed, singleton_mask)
        for field in ("pooled_embeddings", "offence_logits", "sanction_logits"):
            _check(torch.equal(getattr(mean_single, field), getattr(max_single, field)), f"Singleton mean/max differ for {field}")
        try:
            model(embeddings, torch.zeros_like(mask))
        except ValueError as error:
            _check("at least one valid view" in str(error), "Unexpected all-invalid rejection error")
        else:
            raise ValueError("All-invalid action was accepted")

    valid = cache["view_mask"]
    absent = ~valid
    _check(np.isfinite(cache["embeddings"][valid]).all(), "Actual cache contains non-finite valid embeddings")
    actual = BoundaryVARModel(
        input_dim=cache["embeddings"].shape[-1],
        hidden_dim=8,
        dropout=0.0,
        pooling="mean",
    ).eval()
    actual_embeddings = torch.from_numpy(cache["embeddings"]).float()
    actual_mask = torch.from_numpy(valid)
    with torch.inference_mode():
        baseline = actual(actual_embeddings, actual_mask)
        replaced_embeddings = actual_embeddings.clone()
        replaced_embeddings[~actual_mask] = float("nan")
        replaced = actual(replaced_embeddings, actual_mask)
        for field in ("pooled_embeddings", "offence_logits", "sanction_logits"):
            _check(torch.equal(getattr(baseline, field), getattr(replaced, field)), f"Actual-cache absent replacement changed {field}")
    return {
        "status": "passed",
        "manual_valid_view_mean": True,
        "absent_finite_and_nonfinite_invariance": True,
        "singleton_mean_equals_max_embeddings_and_predictions": True,
        "all_invalid_rejected": True,
        "absent_per_view_logits_zero_filled": True,
        "actual_cache_path": str(cache.path),
        "actual_cache_absent_embeddings": int(absent.sum()),
        "actual_cache_nonfinite_absent_embeddings_before_replacement": int((~np.isfinite(cache["embeddings"][absent])).sum()),
        "actual_cache_valid_embeddings_finite": True,
        "scientific_performance_evidence": False,
    }


def _read_predictions(path: Path, cache: BoundaryCache) -> dict[str, Any]:
    _check(path.is_file(), f"Required predictions file does not exist: {path}")
    required = {
        "action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label",
        "view_count", "view_ids", *PROBABILITY_COLUMNS, "candidate_set", "candidate_nll",
        "out_of_set_error", "out_of_set_probability_mass",
    }
    names = [str(value) for value in cache["cohort_names"].tolist()]
    rows = []
    signature = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _check(reader.fieldnames is not None and not (required - set(reader.fieldnames)), f"Saved predictions lack required columns: {path}")
        for index, raw in enumerate(reader):
            _check(index < len(cache), f"Prediction count exceeds validation cache: {path}")
            location = f"{path}:{index + 2}"
            cohort = names[int(cache["cohort_codes"][index])]
            _check(raw["action_id"] == str(cache["action_ids"][index]), f"Action alignment mismatch at {location}")
            _check(raw["match_id"] == str(cache["match_ids"][index]), f"Match alignment mismatch at {location}")
            _check(raw["cohort"] == cohort, f"Cohort mismatch at {location}")
            _check(raw["supervision_mask"] == str(bool(cache["supervision_mask"][index])), f"Supervision mismatch at {location}")
            _check(int(raw["joint_label"]) == int(cache["joint_labels"][index]), f"Joint-label mismatch at {location}")
            _check(int(raw["historical_label"]) == int(cache["historical_labels"][index]), f"Historical-label mismatch at {location}")
            valid_views = cache["view_mask"][index]
            _check(int(raw["view_count"]) == int(valid_views.sum()), f"View-count mismatch at {location}")
            _check(json.loads(raw["view_ids"]) == [str(value) for value in cache["view_ids"][index][valid_views]], f"View-ID mismatch at {location}")
            probabilities = np.asarray([float(raw[column]) for column in PROBABILITY_COLUMNS], dtype=np.float64)
            _check(np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all(), f"Invalid probability at {location}")
            _check(math.isclose(float(probabilities.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-9), f"Probabilities do not sum to one at {location}")
            eligible = cohort != "between" and bool(cache["supervision_mask"][index]) and bool(cache["joint_candidate_mask"][index].any())
            expected_candidates = ";".join(str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])) if eligible else ""
            _check(raw["candidate_set"] == expected_candidates, f"Candidate-set mismatch at {location}")
            mass = float(np.sum(probabilities * cache["joint_candidate_mask"][index])) if eligible else None
            expected_nll = -math.log(max(mass, 1e-12)) if mass is not None else None
            expected_out = float(not bool(cache["joint_candidate_mask"][index, probabilities.argmax()])) if eligible else None
            expected_mass = 1.0 - mass if mass is not None else None
            for field, expected in (("candidate_nll", expected_nll), ("out_of_set_error", expected_out), ("out_of_set_probability_mass", expected_mass)):
                if expected is None:
                    _check(not raw[field].strip(), f"Ineligible row has {field} at {location}")
                else:
                    _check(raw[field].strip() and math.isfinite(float(raw[field])), f"Eligible row lacks {field} at {location}")
                    _assert_close(float(raw[field]), expected, f"{location} {field}")
            rows.append({
                "action_id": raw["action_id"],
                "match_id": raw["match_id"],
                "cohort": cohort,
                "supervision_mask": bool(cache["supervision_mask"][index]),
                "joint_label": int(cache["joint_labels"][index]),
                "view_count": int(valid_views.sum()),
                "probabilities": probabilities,
                "candidate_mask": cache["joint_candidate_mask"][index].copy(),
                "candidate_nll": expected_nll,
                "out_of_set_error": expected_out,
                "out_of_set_probability_mass": expected_mass,
            })
            signature.append(tuple(raw[field] for field in (
                "action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label",
                "view_count", "view_ids", "candidate_set",
            )))
    _check(len(rows) == len(cache), f"Prediction count differs from validation cache: {path}")
    return {"path": str(path), "sha256": _sha256(path), "rows": rows, "signature": signature}


def _finite_mean(values: np.ndarray) -> float | None:
    values = np.asarray(values, dtype=np.float64)
    return float(np.mean(values, dtype=np.float64)) if values.size else None


def _candidate_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if row["candidate_nll"] is not None]
    return {
        "support": len(eligible),
        "matches": len({row["match_id"] for row in eligible}),
        "joint_candidate_nll": _finite_mean(np.asarray([row["candidate_nll"] for row in eligible])),
        "out_of_set_probability_mass": _finite_mean(np.asarray([row["out_of_set_probability_mass"] for row in eligible])),
        "out_of_set_error": _finite_mean(np.asarray([row["out_of_set_error"] for row in eligible])),
        "binary_offence_error": _finite_mean(np.asarray([
            float(
                (
                    row["cohort"] in {"severity_2", "severity_4"}
                    or (row["cohort"] == "clean" and row["joint_label"] > 0)
                )
                != (row["probabilities"][1:].sum() >= 0.5)
            )
            for row in eligible
        ])),
    }


def _calibration_summary(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    if not len(labels):
        return {"nll": None, "multiclass_brier": None, "ece": None, "mce": None, "bins": []}
    true_probabilities = probabilities[np.arange(len(labels)), labels]
    nll = float(np.mean(-np.log(np.clip(true_probabilities, 1e-12, 1.0)), dtype=np.float64))
    targets = np.eye(len(JOINT_LABELS), dtype=np.float64)[labels]
    brier = float(np.mean(np.sum((probabilities - targets) ** 2, axis=1), dtype=np.float64))
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    correct = (predictions == labels).astype(np.float64)
    bin_indices = np.minimum((confidences * 10).astype(np.int64), 9)
    bins = []
    ece = 0.0
    mce = 0.0
    for bin_index in range(10):
        selected = bin_indices == bin_index
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()) if count else None
        confidence = float(confidences[selected].mean()) if count else None
        gap = abs(accuracy - confidence) if count else None
        if gap is not None:
            ece += count / len(labels) * gap
            mce = max(mce, gap)
        bins.append({
            "bin": bin_index,
            "lower": bin_index / 10,
            "upper": (bin_index + 1) / 10,
            "support": count,
            "accuracy": accuracy,
            "mean_confidence": confidence,
            "absolute_gap": gap,
        })
    return {
        "nll": nll,
        "multiclass_brier": brier,
        "ece": float(ece),
        "mce": float(mce),
        "bin_rule": "ten equal-width maximum-joint-confidence bins over [0,1]; min(floor(10*confidence),9); raw uncalibrated probabilities",
        "nll_clip_true_probability": 1e-12,
        "brier_definition": "mean over actions of the sum of four squared probability-target errors",
        "bins": bins,
    }


def _metric_snapshot(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [row for row in rows if row["cohort"] == "clean"]
    clean_probabilities = np.stack([row["probabilities"] for row in clean]) if clean else np.empty((0, 4), dtype=np.float64)
    clean_labels = np.asarray([row["joint_label"] for row in clean], dtype=np.int64)
    joint_predictions = clean_probabilities.argmax(axis=1) if clean else np.asarray([], dtype=np.int64)
    binary_predictions = (clean_probabilities[:, 1:].sum(axis=1) >= 0.5).astype(np.int64) if clean else np.asarray([], dtype=np.int64)
    binary_labels = (clean_labels > 0).astype(np.int64)
    offence = [row for row in clean if row["joint_label"] > 0]
    sanction_labels = np.asarray([row["joint_label"] - 1 for row in offence], dtype=np.int64)
    sanction_probabilities = np.stack([row["probabilities"] for row in offence]) if offence else np.empty((0, 4), dtype=np.float64)
    sanction_predictions = sanction_probabilities[:, 1:].argmax(axis=1) if offence else np.asarray([], dtype=np.int64)
    between = [row for row in rows if row["cohort"] == "between"]
    between_probabilities = np.stack([row["probabilities"] for row in between]) if between else np.empty((0, 4), dtype=np.float64)
    supervised = [row for row in rows if row["cohort"] != "between" and row["candidate_nll"] is not None]
    result = {
        "clean": {
            "support": len(clean),
            "matches": len({row["match_id"] for row in clean}),
            "joint": classification_metrics(clean_labels, joint_predictions, tuple(JOINT_LABELS)),
            "binary_offence": classification_metrics(binary_labels, binary_predictions, BINARY_LABELS),
            "conditional_sanction": classification_metrics(sanction_labels, sanction_predictions, SANCTION_LABELS),
            "probability": _calibration_summary(clean_labels, clean_probabilities),
        },
        "overall_supervised": _candidate_summary(supervised),
        "between": {
            "support": len(between),
            "matches": len({row["match_id"] for row in between}),
            "descriptive_mean_probabilities": {
                name: _finite_mean(between_probabilities[:, index]) if between else None
                for index, name in enumerate(JOINT_LABELS)
            },
            "descriptive_mean_offence_probability": _finite_mean(between_probabilities[:, 1:].sum(axis=1)) if between else None,
            "correctness_metrics": "not defined; Between is descriptive only",
        },
    }
    for cohort in ("severity_2", "severity_4"):
        result[cohort] = _candidate_summary([row for row in rows if row["cohort"] == cohort])
    result["clean"]["joint"]["joint_candidate_nll"] = result["clean"]["probability"]["nll"]
    return result


def _prediction_metrics(predictions: dict[str, Any]) -> dict[str, Any]:
    rows = predictions["rows"]
    result = _metric_snapshot(rows)
    result["view_count_strata"] = {
        str(view_count): _metric_snapshot([row for row in rows if row["view_count"] == view_count])
        for view_count in sorted({row["view_count"] for row in rows})
    }
    return result


def _metric_values(metrics: dict[str, Any]) -> dict[str, float | None]:
    clean = metrics["clean"]
    binary = clean["binary_offence"]
    joint = clean["joint"]
    conditional = clean["conditional_sanction"]
    probability = clean["probability"]
    values = {
        "clean_binary_no_offence_recall": binary["per_class_recall"]["No Offence"],
        "clean_binary_offence_recall": binary["per_class_recall"]["Offence"],
        "clean_binary_balanced_accuracy": binary["balanced_accuracy"],
        "clean_binary_macro_f1": binary["macro_f1"],
        "clean_joint_no_offence_recall": joint["per_class_recall"]["No Offence"],
        "clean_joint_offence_no_card_recall": joint["per_class_recall"]["Offence - No Card"],
        "clean_joint_offence_yellow_recall": joint["per_class_recall"]["Offence - Yellow"],
        "clean_joint_offence_red_recall": joint["per_class_recall"]["Offence - Red"],
        "clean_joint_balanced_accuracy": joint["balanced_accuracy"],
        "clean_joint_macro_f1": joint["macro_f1"],
        "clean_conditional_no_card_recall": conditional["per_class_recall"]["No Card"],
        "clean_conditional_yellow_recall": conditional["per_class_recall"]["Yellow"],
        "clean_conditional_red_recall": conditional["per_class_recall"]["Red"],
        "clean_conditional_balanced_accuracy": conditional["balanced_accuracy"],
        "clean_conditional_macro_f1": conditional["macro_f1"],
        "clean_joint_nll": probability["nll"],
        "clean_joint_multiclass_brier": probability["multiclass_brier"],
        "clean_joint_ece": probability["ece"],
        "clean_joint_mce": probability["mce"],
        "between_mean_offence_probability": metrics["between"]["descriptive_mean_offence_probability"],
    }
    for cohort, prefix in (("severity_2", "severity_2"), ("severity_4", "severity_4"), ("overall_supervised", "overall_supervised")):
        group = metrics[cohort]
        values[f"{prefix}_joint_candidate_nll"] = group["joint_candidate_nll"]
        values[f"{prefix}_out_of_set_probability_mass"] = group["out_of_set_probability_mass"]
        values[f"{prefix}_binary_offence_error"] = group["binary_offence_error"]
        values[f"{prefix}_joint_out_of_set_error"] = group["out_of_set_error"]
    for index, column in enumerate(PROBABILITY_COLUMNS):
        values[f"between_mean_{column}"] = metrics["between"]["descriptive_mean_probabilities"][JOINT_LABELS[index]]
    _check(set(values) == set(METRIC_NAMES), f"Internal metric registry mismatch: {set(METRIC_NAMES) ^ set(values)}")
    return values


def _verify_classification(observed: dict[str, Any], recorded: dict[str, Any], label: str) -> None:
    _check(observed["labels"] == recorded.get("labels"), f"{label}: label order differs")
    _check(observed["class_support"] == recorded.get("class_support"), f"{label}: class support differs")
    _check(observed["confusion_matrix"] == recorded.get("confusion_matrix"), f"{label}: confusion matrix differs")
    _assert_close(observed["balanced_accuracy"], recorded.get("balanced_accuracy"), f"{label} balanced accuracy")
    _assert_close(observed["macro_f1"], recorded.get("macro_f1"), f"{label} macro F1")
    for name, value in observed["per_class_recall"].items():
        _assert_close(value, _nested(recorded, "per_class_recall", name), f"{label} {name} recall")


def _verify_recorded_metrics(metrics: dict[str, Any], recorded: dict[str, Any], label: str) -> None:
    clean = recorded.get("clean")
    severity = recorded.get("primary_severity_2")
    _check(isinstance(clean, dict) and isinstance(severity, dict), f"{label}: recorded metrics lack clean/severity-2 groups")
    _check(clean.get("support") == metrics["clean"]["support"], f"{label}: clean support differs")
    for name in ("joint", "binary_offence", "conditional_sanction"):
        _verify_classification(metrics["clean"][name], clean.get(name, {}), f"{label} clean {name}")
    _assert_close(metrics["clean"]["probability"]["nll"], _nested(clean, "joint", "joint_candidate_nll"), f"{label} clean joint NLL")
    for observed_group, recorded_group, name in (
        (metrics["severity_2"], severity, "severity-2"),
        (metrics["severity_4"], recorded.get("severity_4", {}), "severity-4"),
    ):
        _check(observed_group["support"] == recorded_group.get("support"), f"{label}: {name} support differs")
        _assert_close(observed_group["joint_candidate_nll"], recorded_group.get("joint_candidate_nll"), f"{label} {name} NLL")
        _assert_close(observed_group["out_of_set_error"], recorded_group.get("out_of_set_error"), f"{label} {name} out-of-set error")
        _assert_close(observed_group["out_of_set_probability_mass"], recorded_group.get("out_of_set_probability_mass"), f"{label} {name} out-of-set mass")
    _assert_close(metrics["overall_supervised"]["joint_candidate_nll"], _nested(recorded, "overall_supervised", "joint_candidate_nll"), f"{label} overall NLL")
    for name, value in metrics["between"]["descriptive_mean_probabilities"].items():
        _assert_close(value, _nested(recorded, "between", "descriptive_mean_probabilities", name), f"{label} Between {name}")


def _controlled_config(resolved: dict[str, Any]) -> dict[str, Any]:
    controlled = deepcopy(resolved)
    controlled.pop("config_path", None)
    controlled["method"] = None
    controlled["model"]["pooling"] = None
    controlled["training"]["seed"] = None
    controlled["training"]["output_dir"] = None
    return controlled


def _checkpoint_probabilities(run_path: Path, metadata: dict[str, Any], checkpoint: str, cache: BoundaryCache, batch_size: int) -> np.ndarray:
    model = BoundaryVARModel(
        input_dim=int(metadata["input_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
        dropout=float(metadata["dropout"]),
        pooling=metadata["pooling"],
    )
    load_boundary_checkpoint(model, run_path / checkpoint)
    return predict_boundary_cache(model, cache, batch_size)


def _resolve_pooling_run_dir(
    entry: dict[str, Any],
    manifest_path: Path,
    study: dict[str, Any],
) -> tuple[Path, bool]:
    study_root = manifest_path.parent.resolve()
    recorded = entry.get("run_dir")
    _check(isinstance(recorded, str) and bool(recorded.strip()), "Manifest run has no explicit run_dir")
    recorded_path = Path(recorded).expanduser()
    relative_candidates: list[Path] = []
    study_dir_value = study.get("study_dir")
    if isinstance(study_dir_value, str) and study_dir_value:
        try:
            relative_candidates.append(recorded_path.relative_to(Path(study_dir_value).expanduser()))
        except ValueError:
            pass
    if not recorded_path.is_absolute():
        relative_candidates.append(recorded_path)
    study_id = study.get("study_id")
    if isinstance(study_id, str) and study_id in recorded_path.parts:
        index = recorded_path.parts.index(study_id)
        relative_candidates.append(Path(*recorded_path.parts[index + 1 :]))
    for relative in relative_candidates:
        candidate = (study_root / relative).resolve()
        try:
            candidate.relative_to(study_root)
        except ValueError:
            continue
        if candidate.is_dir():
            return candidate, candidate != recorded_path.resolve()
    run_path, relocated = _resolve_run_dir(entry, manifest_path, study)
    try:
        run_path.relative_to(study_root)
    except ValueError as error:
        raise ValueError(f"Run directory is outside the manifest study directory: {run_path}") from error
    return run_path, relocated


def _iso_timestamp(value: Any, name: str) -> datetime:
    _check(isinstance(value, str) and bool(value.strip()), f"Missing ISO timestamp: {name}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"Invalid ISO timestamp for {name}: {value!r}") from error
    _check(parsed.tzinfo is not None and parsed.utcoffset() is not None, f"Timestamp must include a timezone: {name}")
    return parsed


def _load_run(
    entry: dict[str, Any],
    manifest_path: Path,
    study: dict[str, Any],
    cache: BoundaryCache,
    protocol: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    pooling = entry.get("pooling")
    method = entry.get("method")
    seed = entry.get("seed")
    label = f"{pooling}/{method}/seed-{seed}"
    _check(pooling in POOLINGS and method in METHODS and seed in SEEDS, f"{label}: invalid manifest identity")
    _check(entry.get("status") == "completed" and entry.get("error") is None and entry.get("completed_at"), f"{label}: run is incomplete")
    if not smoke:
        _check(entry.get("smoke") is False and entry.get("pipeline_validation_only") is False, f"{label}: smoke run is not scientific evidence")
        flags = entry.get("smoke_flags", {})
        _check(flags.get("explicit_smoke") is False, f"{label}: explicit smoke flag is set")
        _check(all(flags.get(key) is None for key in ("limit", "epochs_override", "batch_size_override", "learning_rate_override")), f"{label}: scientific CLI override recorded")
    run_path, relocated = _resolve_pooling_run_dir(entry, manifest_path, study)
    _check(run_path.name == entry.get("run_id"), f"{label}: run directory name differs from run_id")
    record = _read_json(run_path / "run.json")
    resolved = _read_yaml(run_path / "resolved_config.yaml")
    source = _read_json(run_path / "source.json")
    split = _read_json(run_path / "split_summary.json")
    metadata = _read_json(run_path / "model_metadata.json")
    best = _read_json(run_path / "best_metrics.json")
    final = _read_json(run_path / "final_metrics.json")
    history = _read_json(run_path / "history.json")
    provenance = _read_json(run_path / "training_provenance.json")
    environment = _read_json(run_path / "environment.json")
    _check(record.get("pooling") == resolved.get("model", {}).get("pooling") == metadata.get("pooling") == pooling, f"{label}: pooling records disagree")
    _check(record.get("method") == resolved.get("method") == metadata.get("method") == method, f"{label}: method records disagree")
    _check(record.get("seed") == _nested(resolved, "training", "seed") == seed, f"{label}: seed records disagree")
    _check(record.get("run_id") == entry.get("run_id") and bool(record.get("run_id")), f"{label}: run_id differs from manifest")
    _check(record.get("test_evaluated") is False, f"{label}: test evaluation is not explicitly false")
    _check(record.get("split", "validation") in {"validation", "valid"}, f"{label}: non-validation split")
    if not smoke:
        _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and not record.get("smoke_reasons"), f"{label}: run.json marks smoke")
        _check(_nested(resolved, "training", "smoke") is False and split.get("smoke") is False and split.get("limit") is None, f"{label}: smoke/limited config")
        _check(split.get("train_provenance_complete") is True and split.get("validation_provenance_complete") is True, f"{label}: incomplete cache provenance")
    _check(split.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration partition was used")
    _check(split.get("fit_match_overlap_with_calibration") == [], f"{label}: fit/calibration overlap")
    _check(split.get("training_seed_independent") is True, f"{label}: split depends on training seed")
    _check(split.get("split_seed") == record.get("split_seed") == _nested(resolved, "training", "split_seed"), f"{label}: split seed mismatch")
    _check(split.get("calibration_fraction") == _nested(resolved, "training", "calibration_fraction"), f"{label}: calibration fraction mismatch")
    _check(_nested(resolved, "training", "class_weighting") in {None, "none"}, f"{label}: class weighting is forbidden")
    _check(record.get("class_weighting") in {None, "none"}, f"{label}: class weights are recorded")
    for key in ("fit_match_fingerprint", "calibration_match_fingerprint"):
        _check(_is_sha256(split.get(key)), f"{label}: invalid {key}")
        if not smoke:
            _check(split[key] == protocol["freeze"][key], f"{label}: {key} differs from frozen protocol")
    _check(record.get("split_summary") == split, f"{label}: split summary differs from run.json")
    _check(record.get("metrics", {}).get("best") == best and record.get("metrics", {}).get("final") == final, f"{label}: embedded best/final metrics differ")
    _check(record.get("best_checkpoint_restored") is True, f"{label}: best checkpoint was not restored")
    _check(record.get("best_checkpoint") == metadata.get("checkpoint") == "best.safetensors", f"{label}: selected checkpoint is not best.safetensors")
    _check(record.get("final_checkpoint") == "final.safetensors" and record.get("final_epoch") == _nested(resolved, "training", "epochs"), f"{label}: final checkpoint/epoch record is invalid")
    _check((run_path / "best.safetensors").is_file() and (run_path / "final.safetensors").is_file(), f"{label}: best/final checkpoint missing")
    _check(record.get("artifacts", {}).get("predictions") == "predictions.csv" and record.get("artifacts", {}).get("final_predictions") == "final_predictions.csv", f"{label}: prediction artifacts are not registered")
    selection = best.get("selection", {})
    selection_rule = {key: selection.get(key) for key in ("metric", "direction", "calibrated")}
    _check(selection_rule == {"metric": "validation_severity_2_joint_candidate_nll", "direction": "minimize", "calibrated": False}, f"{label}: checkpoint selection differs")
    epochs = history.get("epochs")
    _check(isinstance(epochs, list) and len(epochs) == _nested(resolved, "training", "epochs"), f"{label}: history is incomplete")
    _check([epoch.get("epoch") for epoch in epochs] == list(range(1, len(epochs) + 1)), f"{label}: history epoch order is invalid")
    selection_values = [_nested(epoch, "validation", "validation_severity_2_joint_candidate_nll") for epoch in epochs]
    _check(all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in selection_values), f"{label}: non-finite selection history")
    best_epoch = min(range(len(epochs)), key=lambda index: selection_values[index]) + 1
    _check(record.get("best_epoch") == entry.get("best_epoch") == best_epoch, f"{label}: selected epoch is not the earliest strict-improvement minimum")
    _assert_close(_nested(best, "primary_severity_2", "joint_candidate_nll"), selection_values[best_epoch - 1], f"{label} selected NLL")
    _assert_close(_nested(final, "primary_severity_2", "joint_candidate_nll"), selection_values[-1], f"{label} final NLL")
    _check(record.get("training_provenance") == provenance == entry.get("training_provenance"), f"{label}: training provenance records differ")
    _check(_is_sha256(provenance.get("initial_parameter_sha256")), f"{label}: invalid initial parameter hash")
    _check(_is_sha256(provenance.get("batch_order_fingerprint")), f"{label}: invalid batch-order fingerprint")
    _check(provenance.get("additional_rng_consumption") is False, f"{label}: provenance must not consume RNG")
    _check(provenance.get("batch_order_epochs") == len(epochs) and provenance.get("batch_size") == _nested(resolved, "training", "batch_size"), f"{label}: batch provenance differs from training config")
    _check(isinstance(provenance.get("initial_parameter_hash_algorithm"), str) and "before optimizer construction" in provenance["initial_parameter_hash_algorithm"], f"{label}: initial hash algorithm is not canonical pre-optimization provenance")
    _check(isinstance(provenance.get("batch_order_fingerprint_algorithm"), str) and "existing seeded fit-index randperm" in provenance["batch_order_fingerprint_algorithm"], f"{label}: batch-order algorithm is missing")
    run_source = record.get("source", {})
    for key in ("source_config", "config_sha256", "code_revision"):
        _check(run_source.get(key) == source.get(key), f"{label}: source provenance differs for {key}")
    _check(source.get("config_sha256") == protocol["config_sha256"] == _nested(study, "config", "sha256"), f"{label}: source config hash differs from immutable protocol")
    if not smoke:
        _check(isinstance(source.get("code_revision"), str) and bool(source["code_revision"]), f"{label}: source revision is missing")
    source_files = source.get("source_files_sha256")
    _check(isinstance(source_files, dict) and source_files and all(_is_sha256(value) for value in source_files.values()), f"{label}: source file hashes are incomplete")
    caches = record.get("caches", {})
    for split_name in ("train", "validation"):
        recorded_cache = caches.get(split_name)
        _check(isinstance(recorded_cache, dict) and recorded_cache == source.get(f"{split_name}_cache"), f"{label}: {split_name} cache provenance differs")
        _check(_is_sha256(recorded_cache.get("sha256")), f"{label}: invalid {split_name} cache hash")
        _check(recorded_cache.get("sha256") == _nested(study, "caches", split_name, "sha256"), f"{label}: manifest {split_name} cache hash differs")
        if not smoke:
            _check(recorded_cache["sha256"] == protocol["freeze"]["cache_sha256"][split_name], f"{label}: {split_name} cache differs from frozen hash")
            _check(recorded_cache.get("complete") is True and recorded_cache.get("partial") is False and recorded_cache.get("smoke_cache") is False, f"{label}: partial/incomplete {split_name} cache")
    _check(caches["validation"]["sha256"] == cache.sha256, f"{label}: actual validation cache hash differs")
    _check(caches["validation"]["actions"] == len(cache), f"{label}: actual validation action count differs")
    predictions_by_checkpoint = {}
    metrics_by_checkpoint = {}
    values_by_checkpoint = {}
    reproduction = {}
    for checkpoint_kind, filename, recorded_metrics, checkpoint_name in (
        ("selected", "predictions.csv", best, "best.safetensors"),
        ("final", "final_predictions.csv", final, "final.safetensors"),
    ):
        predictions = _read_predictions(run_path / filename, cache)
        metrics = _prediction_metrics(predictions)
        _verify_recorded_metrics(metrics, recorded_metrics, f"{label} {checkpoint_kind}")
        if checkpoint_kind == "selected":
            model, loaded_metadata = load_boundary_run(run_path)
            _check(loaded_metadata == metadata, f"{label}: model metadata changed during best loading")
            reproduced = predict_boundary_cache(model, cache, int(_nested(resolved, "training", "batch_size")))
        else:
            reproduced = _checkpoint_probabilities(run_path, metadata, checkpoint_name, cache, int(_nested(resolved, "training", "batch_size")))
        saved = np.stack([row["probabilities"] for row in predictions["rows"]])
        max_error = float(np.abs(saved - reproduced).max(initial=0.0))
        _check(max_error <= 1e-12, f"{label}: {checkpoint_kind} checkpoint does not reproduce saved probabilities")
        reproduction[checkpoint_kind] = {"status": "passed", "max_absolute_probability_error": max_error, "checkpoint_sha256": _sha256(run_path / checkpoint_name)}
        predictions_by_checkpoint[checkpoint_kind] = predictions
        metrics_by_checkpoint[checkpoint_kind] = metrics
        values_by_checkpoint[checkpoint_kind] = _metric_values(metrics)
    _check(predictions_by_checkpoint["selected"]["signature"] == predictions_by_checkpoint["final"]["signature"], f"{label}: selected/final static prediction signatures differ")
    return {
        "pooling": pooling,
        "method": method,
        "seed": seed,
        "run_id": record["run_id"],
        "run_path": str(run_path),
        "path_relocated": relocated,
        "best_epoch": best_epoch,
        "final_epoch": len(epochs),
        "source": source,
        "source_files_sha256": source_files,
        "controlled_config": _controlled_config(resolved),
        "split_summary": split,
        "caches": caches,
        "selection_rule": selection_rule,
        "training_provenance": provenance,
        "environment": {key: value for key, value in environment.items() if key != "captured_at"},
        "predictions": predictions_by_checkpoint,
        "metrics": metrics_by_checkpoint,
        "metric_values": values_by_checkpoint,
        "checkpoint_reproduction": reproduction,
    }


def _load_validation_cache(protocol: dict[str, Any], manifest_path: Path, study: dict[str, Any], smoke: bool) -> BoundaryCache:
    limit = None
    if smoke and study.get("runs"):
        run_path, _ = _resolve_pooling_run_dir(study["runs"][0], manifest_path, study)
        limit = _read_json(run_path / "split_summary.json").get("limit")
    cache = load_boundary_cache(protocol["data"]["validation_cache"], limit=limit)
    load_and_validate_cache_provenance(cache, "validation")
    if not smoke:
        _check(cache.provenance_complete and not cache.smoke_cache, "Scientific validation cache is partial or incomplete")
        _check(cache.sha256 == protocol["freeze"]["cache_sha256"]["validation"], "Actual validation cache differs from frozen hash")
    return cache


def _load_study(manifest_path_value: str | Path, protocol: dict[str, Any], smoke: bool) -> tuple[dict[str, Any], BoundaryCache]:
    manifest_path = Path(manifest_path_value).expanduser().resolve()
    study = _read_json(manifest_path)
    _check(study.get("status") == "completed" and study.get("completed_at"), "Study is not completed")
    study_started = _iso_timestamp(study.get("started_at"), "study started_at")
    study_completed = _iso_timestamp(study.get("completed_at"), "study completed_at")
    _check(study_started <= study_completed, "Study started_at is after completed_at")
    _check(study.get("test_evaluated") is False, "Study must explicitly record test_evaluated=false")
    if not smoke:
        _check(study.get("smoke") is False and study.get("pipeline_validation_only") is False, "Smoke study is not scientific evidence")
    _check(study.get("poolings") == list(POOLINGS), "Study poolings must be exactly [max, mean]")
    _check(study.get("methods") == list(METHODS), "Study methods must be exactly [candidate, soft]")
    _check(study.get("seeds") == list(SEEDS), "Study seeds must be exactly [42, 43, 44]")
    entries = study.get("runs")
    _check(isinstance(entries, list) and len(entries) == 12, "Manifest must explicitly contain exactly 12 runs")
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for entry in entries:
        _check(isinstance(entry, dict), "Invalid manifest run entry")
        run_started = _iso_timestamp(entry.get("started_at"), "run started_at")
        run_completed = _iso_timestamp(entry.get("completed_at"), "run completed_at")
        _check(study_started <= run_started <= run_completed <= study_completed, "Run timestamps fall outside the study interval")
        key = (entry.get("pooling"), entry.get("method"), entry.get("seed"))
        grouped.setdefault(key, []).append(entry)
    expected = {(pooling, method, seed) for pooling in POOLINGS for method in METHODS for seed in SEEDS}
    _check(set(grouped) == expected and all(len(group) == 1 for group in grouped.values()), "Manifest must contain each pooling/method/seed combination exactly once")
    resolved_run_paths = [
        _resolve_pooling_run_dir(group[0], manifest_path, study)[0]
        for group in grouped.values()
    ]
    _check(len(set(resolved_run_paths)) == len(resolved_run_paths), "Manifest contains duplicate resolved run paths")
    cache = _load_validation_cache(protocol, manifest_path, study, smoke)
    runs = {key: _load_run(group[0], manifest_path, study, cache, protocol, smoke) for key, group in grouped.items()}
    return {
        "study_id": study.get("study_id"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "source": study.get("source"),
        "runs": runs,
    }, cache


def _audit_study(study: dict[str, Any], cache: BoundaryCache, protocol: dict[str, Any], smoke: bool) -> dict[str, Any]:
    runs = list(study["runs"].values())
    reference = runs[0]
    for run in runs[1:]:
        label = f"{run['pooling']}/{run['method']}/seed-{run['seed']}"
        _check(run["controlled_config"] == reference["controlled_config"], f"Controlled settings differ beyond pooling/method/seed for {label}")
        _check(run["split_summary"] == reference["split_summary"], f"Split/support records differ for {label}")
        _check(run["source"].get("code_revision") == reference["source"].get("code_revision"), f"Source revision differs for {label}")
        _check(run["source"].get("config_sha256") == reference["source"].get("config_sha256"), f"Source config hash differs for {label}")
        _check(run["source_files_sha256"] == reference["source_files_sha256"], f"Source file hashes differ for {label}")
        _check(run["environment"] == reference["environment"], f"Environment differs for {label}")
        _check(run["selection_rule"] == reference["selection_rule"], f"Checkpoint selection differs for {label}")
        for split_name in ("train", "validation"):
            _check(run["caches"][split_name]["sha256"] == reference["caches"][split_name]["sha256"], f"{split_name} cache differs for {label}")
            _check(run["caches"][split_name].get("extraction_compatibility") == reference["caches"][split_name].get("extraction_compatibility"), f"{split_name} extractor differs for {label}")
        _check(run["predictions"]["selected"]["signature"] == reference["predictions"]["selected"]["signature"], f"Static selected-prediction signature differs for {label}")
        _check(run["predictions"]["final"]["signature"] == reference["predictions"]["final"]["signature"], f"Static final-prediction signature differs for {label}")
    _check(study["source"].get("code_revision") == reference["source"].get("code_revision"), "Manifest and run source revisions differ")
    _check(study["source"].get("config_sha256") == reference["source"].get("config_sha256"), "Manifest and run config hashes differ")
    pairing = []
    for method in METHODS:
        for seed in SEEDS:
            max_run = study["runs"][("max", method, seed)]
            mean_run = study["runs"][("mean", method, seed)]
            max_provenance = max_run["training_provenance"]
            mean_provenance = mean_run["training_provenance"]
            _check(max_provenance["initial_parameter_sha256"] == mean_provenance["initial_parameter_sha256"], f"Initial parameter hash differs for {method} seed={seed}")
            _check(max_provenance["batch_order_fingerprint"] == mean_provenance["batch_order_fingerprint"], f"Batch-order fingerprint differs for {method} seed={seed}")
            pairing.append({
                "method": method,
                "seed": seed,
                "initial_parameter_sha256": max_provenance["initial_parameter_sha256"],
                "batch_order_fingerprint": max_provenance["batch_order_fingerprint"],
                "matched": True,
            })
    metrics = reference["metrics"]["selected"]
    supports = {
        "all": {"actions": len(cache), "matches": len({row["match_id"] for row in reference["predictions"]["selected"]["rows"]})},
        "clean": {
            "actions": metrics["clean"]["support"],
            "matches": metrics["clean"]["matches"],
            "no_offence_actions": metrics["clean"]["joint"]["class_support"]["No Offence"],
            "offence_actions": int(metrics["clean"]["support"] - metrics["clean"]["joint"]["class_support"]["No Offence"]),
        },
        "severity_2": {"actions": metrics["severity_2"]["support"], "matches": metrics["severity_2"]["matches"]},
        "severity_4": {"actions": metrics["severity_4"]["support"], "matches": metrics["severity_4"]["matches"]},
        "between": {"actions": metrics["between"]["support"], "matches": metrics["between"]["matches"]},
    }
    if not smoke:
        _check(supports == protocol["freeze"]["validation_support"], f"Validation supports differ from frozen protocol: {supports}")
        for run in runs:
            for value in run["metric_values"]["selected"].values():
                _check(value is not None, f"Undefined mandatory selected metric for {run['pooling']}/{run['method']}/seed-{run['seed']}")
    mask_audit = audit_masked_pooling(cache)
    return {
        "status": "passed",
        "scientific_audit": not smoke,
        "completed_runs": 12,
        "fresh_runs_in_one_manifest": True,
        "completed_non_smoke_manifest": not smoke,
        "test_evaluated": False,
        "code_revision": reference["source"].get("code_revision"),
        "config_sha256": reference["source"].get("config_sha256"),
        "canonical_protocol_sha256": protocol["canonical_protocol_sha256"],
        "controlled_settings": "Identical resolved settings after masking only method, training seed, output directory, and model.pooling; identical environments and source file hashes",
        "cache_sha256": {name: reference["caches"][name]["sha256"] for name in ("train", "validation")},
        "fit_match_fingerprint": reference["split_summary"]["fit_match_fingerprint"],
        "calibration_match_fingerprint": reference["split_summary"]["calibration_match_fingerprint"],
        "static_prediction_signatures_identical_selected_and_final": True,
        "checkpoint_selection_and_restoration": "Earliest strict minimum of raw validation severity-2 candidate NLL; best restored and best/final probabilities reproduced within 1e-12",
        "class_weights_thresholds_calibration": "No class weights, fitted thresholds, or probability calibration; fixed 0.5 binary and raw four-way argmax rules only",
        "initial_and_batch_pairing": pairing,
        "supports": supports,
        "mask_checks": mask_audit,
    }


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    public = {key: value for key, value in run.items() if key not in {"predictions", "controlled_config"}}
    public["predictions"] = {
        checkpoint: {
            "path": predictions["path"],
            "sha256": predictions["sha256"],
        }
        for checkpoint, predictions in run["predictions"].items()
    }
    return public


def _paired_results(study: dict[str, Any], checkpoint: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    paired = []
    for contrast, definition in CONTRASTS.items():
        for seed in SEEDS:
            if "baseline" in definition:
                baseline = study["runs"][(*definition["baseline"], seed)]
                comparison = study["runs"][(*definition["comparison"], seed)]
                for metric in METRIC_NAMES:
                    before = baseline["metric_values"][checkpoint][metric]
                    after = comparison["metric_values"][checkpoint][metric]
                    paired.append({
                        "contrast": contrast,
                        "role": definition["role"],
                        "seed": seed,
                        "metric": metric,
                        "baseline_pooling": definition["baseline"][0],
                        "baseline_method": definition["baseline"][1],
                        "comparison_pooling": definition["comparison"][0],
                        "comparison_method": definition["comparison"][1],
                        "baseline": before,
                        "comparison": after,
                        "delta": _delta(after, before),
                        "baseline_run_id": baseline["run_id"],
                        "comparison_run_id": comparison["run_id"],
                    })
            else:
                for metric in METRIC_NAMES:
                    candidate = _delta(
                        study["runs"][("mean", "candidate", seed)]["metric_values"][checkpoint][metric],
                        study["runs"][("max", "candidate", seed)]["metric_values"][checkpoint][metric],
                    )
                    soft = _delta(
                        study["runs"][("mean", "soft", seed)]["metric_values"][checkpoint][metric],
                        study["runs"][("max", "soft", seed)]["metric_values"][checkpoint][metric],
                    )
                    paired.append({
                        "contrast": contrast,
                        "role": definition["role"],
                        "seed": seed,
                        "metric": metric,
                        "baseline_pooling": None,
                        "baseline_method": None,
                        "comparison_pooling": None,
                        "comparison_method": None,
                        "baseline": soft,
                        "comparison": candidate,
                        "delta": _delta(candidate, soft),
                        "baseline_run_id": None,
                        "comparison_run_id": None,
                    })
    aggregates = {}
    for contrast in CONTRASTS:
        aggregates[contrast] = {}
        for metric in METRIC_NAMES:
            rows = [row for row in paired if row["contrast"] == contrast and row["metric"] == metric]
            aggregates[contrast][metric] = {
                "baseline_mean": _mean([row["baseline"] for row in rows]),
                "comparison_mean": _mean([row["comparison"] for row in rows]),
                "delta_mean": _mean([row["delta"] for row in rows]),
                "per_seed_delta": {str(row["seed"]): row["delta"] for row in rows},
            }
    arms = {}
    for pooling in POOLINGS:
        for method in METHODS:
            selected = [study["runs"][(pooling, method, seed)] for seed in SEEDS]
            arms[f"{pooling}/{method}"] = {
                "seeds": list(SEEDS),
                "selected_epochs": [run["best_epoch"] for run in selected] if checkpoint == "selected" else [run["final_epoch"] for run in selected],
                "metrics": {
                    metric: _mean([run["metric_values"][checkpoint][metric] for run in selected])
                    for metric in METRIC_NAMES
                },
            }
    for row in paired:
        row["mean_delta_over_seeds"] = aggregates[row["contrast"]][row["metric"]]["delta_mean"]
    return paired, aggregates, arms


def _cluster_statistics(run: dict[str, Any], checkpoint: str, clean_matches: list[str], severity_matches: list[str]) -> dict[str, Any]:
    clean_index = {match: index for index, match in enumerate(clean_matches)}
    severity_index = {match: index for index, match in enumerate(severity_matches)}
    joint = np.zeros((len(clean_matches), 4, 4), dtype=np.int64)
    binary = np.zeros((len(clean_matches), 2, 2), dtype=np.int64)
    severity_count = np.zeros(len(severity_matches), dtype=np.int64)
    severity_nll = np.zeros(len(severity_matches), dtype=np.float64)
    severity_binary_error = np.zeros(len(severity_matches), dtype=np.float64)
    severity_joint_error = np.zeros(len(severity_matches), dtype=np.float64)
    for row in run["predictions"][checkpoint]["rows"]:
        if row["cohort"] == "clean":
            cluster = clean_index[row["match_id"]]
            label = row["joint_label"]
            probabilities = row["probabilities"]
            joint[cluster, label, int(probabilities.argmax())] += 1
            binary[cluster, int(label > 0), int(probabilities[1:].sum() >= 0.5)] += 1
        elif row["cohort"] == "severity_2" and row["candidate_nll"] is not None:
            cluster = severity_index[row["match_id"]]
            severity_count[cluster] += 1
            severity_nll[cluster] += row["candidate_nll"]
            severity_binary_error[cluster] += float(row["probabilities"][1:].sum() < 0.5)
            severity_joint_error[cluster] += row["out_of_set_error"]
    return {
        "joint": joint,
        "binary": binary,
        "severity_count": severity_count,
        "severity_nll": severity_nll,
        "severity_binary_error": severity_binary_error,
        "severity_joint_error": severity_joint_error,
    }


def _matrix_rates(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    supports = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    true_positive = np.diagonal(matrix, axis1=-2, axis2=-1)
    recalls = np.divide(true_positive, supports, out=np.full(true_positive.shape, np.nan, dtype=np.float64), where=supports > 0)
    f1_denominator = supports + predicted
    f1 = np.divide(2 * true_positive, f1_denominator, out=np.full(true_positive.shape, np.nan, dtype=np.float64), where=f1_denominator > 0)
    recall_counts = np.isfinite(recalls).sum(axis=-1)
    f1_counts = np.isfinite(f1).sum(axis=-1)
    balanced = np.divide(
        np.nansum(recalls, axis=-1),
        recall_counts,
        out=np.full(recall_counts.shape, np.nan, dtype=np.float64),
        where=recall_counts > 0,
    )
    macro_f1 = np.divide(
        np.nansum(f1, axis=-1),
        f1_counts,
        out=np.full(f1_counts.shape, np.nan, dtype=np.float64),
        where=f1_counts > 0,
    )
    return recalls, np.stack([balanced, macro_f1], axis=-1)


def _resampled_metric_arrays(statistics: dict[str, Any], clean_multiplicities: np.ndarray, severity_multiplicities: np.ndarray) -> dict[str, np.ndarray]:
    joint_matrices = np.einsum("rm,mab->rab", clean_multiplicities, statistics["joint"], optimize=True)
    binary_matrices = np.einsum("rm,mab->rab", clean_multiplicities, statistics["binary"], optimize=True)
    joint_recalls, joint_aggregates = _matrix_rates(joint_matrices)
    binary_recalls, binary_aggregates = _matrix_rates(binary_matrices)
    severity_count = severity_multiplicities @ statistics["severity_count"]
    severity_denominator = np.where(severity_count > 0, severity_count, 1)
    severity_nll = (severity_multiplicities @ statistics["severity_nll"]) / severity_denominator
    severity_binary = (severity_multiplicities @ statistics["severity_binary_error"]) / severity_denominator
    severity_joint = (severity_multiplicities @ statistics["severity_joint_error"]) / severity_denominator
    severity_nll[severity_count == 0] = np.nan
    severity_binary[severity_count == 0] = np.nan
    severity_joint[severity_count == 0] = np.nan
    return {
        "clean_binary_no_offence_recall": binary_recalls[:, 0],
        "clean_joint_no_offence_recall": joint_recalls[:, 0],
        "clean_binary_balanced_accuracy": binary_aggregates[:, 0],
        "clean_binary_offence_recall": binary_recalls[:, 1],
        "clean_joint_balanced_accuracy": joint_aggregates[:, 0],
        "clean_joint_macro_f1": joint_aggregates[:, 1],
        "severity_2_joint_candidate_nll": severity_nll,
        "severity_2_binary_offence_error": severity_binary,
        "severity_2_joint_out_of_set_error": severity_joint,
    }


def _match_cluster_bootstrap(
    study: dict[str, Any],
    checkpoint: str,
    paired: list[dict[str, Any]],
    resamples: int,
    bootstrap_seed: int,
    draws: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    _check(isinstance(resamples, int) and not isinstance(resamples, bool) and resamples > 0, "Bootstrap resamples must be positive")
    reference = study["runs"][("max", "candidate", 42)]["predictions"][checkpoint]["rows"]
    clean_matches = sorted({row["match_id"] for row in reference if row["cohort"] == "clean"})
    severity_matches = sorted({row["match_id"] for row in reference if row["cohort"] == "severity_2" and row["candidate_nll"] is not None})
    _check(clean_matches and severity_matches, "Bootstrap requires non-empty clean and severity-2 match cohorts")
    if draws is None:
        rng = np.random.default_rng(bootstrap_seed)
        clean_draws = []
        severity_draws = []
        for _ in range(resamples):
            clean_draws.append(
                np.bincount(
                    rng.integers(0, len(clean_matches), size=len(clean_matches)),
                    minlength=len(clean_matches),
                )
            )
            severity_draws.append(
                np.bincount(
                    rng.integers(0, len(severity_matches), size=len(severity_matches)),
                    minlength=len(severity_matches),
                )
            )
        clean_multiplicities = np.asarray(clean_draws, dtype=np.int64)
        severity_multiplicities = np.asarray(severity_draws, dtype=np.int64)
    else:
        clean_multiplicities, severity_multiplicities = draws
    arrays = {
        key: _resampled_metric_arrays(
            _cluster_statistics(run, checkpoint, clean_matches, severity_matches),
            clean_multiplicities,
            severity_multiplicities,
        )
        for key, run in study["runs"].items()
    }
    results = {}
    for contrast, definition in CONTRASTS.items():
        results[contrast] = {}
        for metric in BOOTSTRAP_METRICS:
            seed_deltas = []
            for seed in SEEDS:
                if "baseline" in definition:
                    before = arrays[(*definition["baseline"], seed)][metric]
                    after = arrays[(*definition["comparison"], seed)][metric]
                    seed_deltas.append(after - before)
                else:
                    candidate = arrays[("mean", "candidate", seed)][metric] - arrays[("max", "candidate", seed)][metric]
                    soft = arrays[("mean", "soft", seed)][metric] - arrays[("max", "soft", seed)][metric]
                    seed_deltas.append(candidate - soft)
            replicates = np.mean(np.stack(seed_deltas, axis=0), axis=0)
            valid = replicates[np.isfinite(replicates)]
            observed_rows = [row for row in paired if row["contrast"] == contrast and row["metric"] == metric]
            observed = _mean([row["delta"] for row in observed_rows])
            record = {
                "observed_mean_delta": observed,
                "resamples": resamples,
                "valid_resamples": int(valid.size),
                "undefined_resamples": int(resamples - valid.size),
                "matches": len(severity_matches) if metric.startswith("severity_2_") else len(clean_matches),
                "actions_per_run_per_seed": (
                    sum(1 for row in reference if row["cohort"] == "severity_2" and row["candidate_nll"] is not None)
                    if metric.startswith("severity_2_")
                    else sum(1 for row in reference if row["cohort"] == "clean")
                ),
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
            results[contrast][metric] = record
    return {
        "method": "paired validation match-cluster percentile bootstrap",
        "interval": "95% percentile over valid replicates",
        "resamples": resamples,
        "bootstrap_seed": bootstrap_seed,
        "seed_aggregation": "Compute each contrast separately within each seed on shared draws, then average the three seed-level deltas",
        "sampling": "Independent clean and severity-2 match draws; each draw is shared across pooling arms, supervision methods, seeds, and contrasts, with all actions and duplicate match multiplicities retained",
        "undefined_policy": "Undefined values remain null and are counted, never converted to zero",
        "scope_note": "Validation match sampling conditional on trained checkpoints; training-seed and checkpoint-selection variability are omitted",
        "results": results,
    }


def _compare(value: float | None, operator: str, target: float) -> bool | None:
    if value is None or not math.isfinite(float(value)):
        return None
    if operator == "gt":
        return bool(value > target)
    if operator == "gte":
        return bool(value >= target)
    if operator == "lte":
        return bool(value <= target)
    raise ValueError(f"Unsupported gate operator: {operator}")


def _gate_results(protocol: dict[str, Any], study: dict[str, Any], aggregates: dict[str, Any], bootstrap: dict[str, Any], resamples: int) -> tuple[list[dict[str, Any]], bool]:
    results = []
    gated_intervals_complete = True
    primary = "candidate_mean_minus_max"
    for metric, requirements in protocol["decision"]["candidate_gates"].items():
        for requirement, rule in requirements.items():
            operator, target = next(iter(rule.items()))
            if requirement == "mean_value_each_seed":
                values = [study["runs"][("mean", "candidate", seed)]["metric_values"]["selected"][metric] for seed in SEEDS]
                observed: Any = values
                comparisons = [_compare(value, operator, target) for value in values]
                passed = all(value is True for value in comparisons) if all(value is not None for value in comparisons) else None
            elif requirement == "per_seed_delta":
                values = [aggregates[primary][metric]["per_seed_delta"][str(seed)] for seed in SEEDS]
                observed = values
                comparisons = [_compare(value, operator, target) for value in values]
                passed = all(value is True for value in comparisons) if all(value is not None for value in comparisons) else None
            elif requirement == "delta_mean_over_seeds":
                observed = aggregates[primary][metric]["delta_mean"]
                passed = _compare(observed, operator, target)
            elif requirement in {"delta_ci95_lower", "delta_ci95_upper"}:
                interval = bootstrap["results"][primary][metric]
                observed = interval["lower_95"] if requirement.endswith("lower") else interval["upper_95"]
                complete = interval["valid_resamples"] == resamples and interval["undefined_resamples"] == 0
                gated_intervals_complete = gated_intervals_complete and complete
                passed = _compare(observed, operator, target) if complete else None
            else:
                raise ValueError(f"Unsupported frozen gate requirement: {requirement}")
            results.append({
                "metric": metric,
                "requirement": requirement,
                "operator": operator,
                "target": target,
                "observed": observed,
                "status": "passed" if passed is True else "failed" if passed is False else "incomplete",
                "passed": passed,
            })
    return results, gated_intervals_complete


def _decision(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    gates: list[dict[str, Any]],
    gated_intervals_complete: bool,
    bootstrap: dict[str, Any],
    smoke: bool,
) -> dict[str, Any]:
    primary_bootstrap = bootstrap["results"]["candidate_mean_minus_max"]
    primary_bootstrap_available = all(record["valid_resamples"] > 0 for record in primary_bootstrap.values())
    if smoke:
        status = "pipeline_validation_only"
        reason = "Explicit non-scientific smoke reporting; gates are numerical diagnostics only"
    elif audit["status"] != "passed" or not gated_intervals_complete or not primary_bootstrap_available or any(gate["passed"] is None for gate in gates):
        status = "inconclusive"
        reason = "Audit, artifact, or required bootstrap incompleteness takes precedence over performance gates"
    elif any(gate["passed"] is False for gate in gates):
        status = "rejected"
        reason = "At least one candidate performance gate failed under valid audits; soft cannot rescue candidate"
    else:
        status = "passed"
        reason = "All candidate gates passed; final-protocol review only"
    return {
        "status": status,
        "reason": reason,
        "precedence": list(protocol["decision"]["audit_precedence"] if isinstance(protocol["decision"]["audit_precedence"], list) else [protocol["decision"]["audit_precedence"]]),
        "candidate_gates": gates,
        "all_candidate_gates_passed": all(gate["passed"] is True for gate in gates),
        "gated_intervals_require_all_resamples": True,
        "gated_intervals_complete": gated_intervals_complete,
        "primary_bootstrap_available": primary_bootstrap_available,
        "soft_can_override_candidate": False,
        "passing_unlocks": "final_protocol_review_only",
        "test_evaluated": False,
        "test_unlocked": False,
        "final_epoch_sensitivity_affects_decision": False,
    }


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(handle: Any, columns: list[str], rows: list[dict[str, Any]]) -> None:
    handle.write("| " + " | ".join(columns) + " |\n")
    handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(_display(row.get(column)) for column in columns) + " |\n")
    handle.write("\n")


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Pre-registered BoundaryVAR pooling study\n\n")
        if report["scope"]["pipeline_validation_only"]:
            handle.write("**PIPELINE VALIDATION ONLY. This smoke report supports no scientific pooling conclusion. No test evaluation was performed.**\n\n")
        else:
            handle.write("**VALIDATION ONLY. Fresh current-code runs; raw uncalibrated probabilities; no test evaluation. Passing unlocks final-protocol review only.**\n\n")
        handle.write(f"Decision: **{report['decision']['status']}**. {report['decision']['reason']}.\n\n")
        audit = report["scientific_audit"]
        if audit["status"] == "passed":
            handle.write("## Controlled audit\n\n")
            handle.write(f"All 12 explicit runs share revision `{audit['code_revision']}`, config hash `{audit['config_sha256']}`, caches, splits, static prediction signatures, environment, and controlled settings. Only pooling differs within each method/seed pair. Initial parameter hashes and batch-order fingerprints match all six pairs. Best and final checkpoints reproduce saved probabilities.\n\n")
            _markdown_table(handle, ["cohort", "support"], [{"cohort": name, "support": json.dumps(values)} for name, values in audit["supports"].items()])
            for checkpoint, title in (("selected", "Selected best checkpoints"), ("final", "Final-epoch sensitivity")):
                handle.write(f"## {title}\n\n")
                if checkpoint == "final":
                    handle.write("Sensitivity only. These results cannot change the decision or substitute for the selected arm.\n\n")
                rows = []
                for contrast, metrics in report[checkpoint]["aggregates"].items():
                    for metric, values in metrics.items():
                        interval = report[checkpoint]["bootstrap"]["results"].get(contrast, {}).get(metric)
                        rows.append({
                            "contrast": contrast,
                            "metric": metric,
                            "baseline_mean": values["baseline_mean"],
                            "comparison_mean": values["comparison_mean"],
                            "delta_mean": values["delta_mean"],
                            "lower_95": interval.get("lower_95") if interval else None,
                            "upper_95": interval.get("upper_95") if interval else None,
                            "valid": interval.get("valid_resamples") if interval else None,
                        })
                _markdown_table(handle, ["contrast", "metric", "baseline_mean", "comparison_mean", "delta_mean", "lower_95", "upper_95", "valid"], rows)
            handle.write("Per-run full outcomes, ten-bin ECE/MCE details, confusion matrices, Between probabilities, selected epochs, and available-view-count strata are in `pooling_report.json`. Per-seed values and all bootstrap valid/undefined counts are in the paired CSV files.\n\n")
        else:
            handle.write("## Audit failure\n\n")
            for reason in audit.get("failures", []):
                handle.write(f"- {reason}\n")
            handle.write("\n")
        handle.write("## Candidate gates\n\n")
        for gate in report["decision"]["candidate_gates"]:
            handle.write(f"- `{gate['metric']}` / `{gate['requirement']}`: **{gate['status'].upper()}**; observed `{_display(gate['observed'])}`; requirement `{gate['operator']} {gate['target']}`.\n")
        handle.write("\nFinal-epoch outputs never affect these gates. Soft-supervision and interaction contrasts are secondary and cannot rescue candidate.\n")


def _write_artifact_manifest(output_dir: Path) -> Path:
    path = output_dir / "artifact_manifest.json"
    files = {name: _sha256(output_dir / name) for name in ARTIFACT_NAMES}
    _write_json(path, {"format_version": 1, "files": files})
    return path


def _incomplete_gates(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "metric": metric,
            "requirement": requirement,
            "operator": next(iter(rule)),
            "target": next(iter(rule.values())),
            "observed": None,
            "status": "incomplete",
            "passed": None,
        }
        for metric, requirements in protocol["decision"]["candidate_gates"].items()
        for requirement, rule in requirements.items()
    ]


def _failure_report(protocol: dict[str, Any], manifest_path: str | Path, smoke: bool, resamples: int, error: Exception) -> dict[str, Any]:
    reason = f"{type(error).__name__}: {error}"
    return {
        "format_version": 1,
        "experiment": protocol["experiment"],
        "scope": {
            "label": "PIPELINE VALIDATION ONLY" if smoke else "VALIDATION ONLY",
            "pipeline_validation_only": smoke,
            "test_evaluated": False,
            "test_unlocked": False,
        },
        "study_manifest": str(Path(manifest_path).expanduser().resolve()),
        "scientific_audit": {"status": "failed", "failures": [reason]},
        "decision": {
            "status": "pipeline_validation_only" if smoke else "inconclusive",
            "reason": "Smoke audit failure" if smoke else "Audit/artifact/bootstrap failure takes precedence",
            "candidate_gates": _incomplete_gates(protocol),
            "all_candidate_gates_passed": False,
            "gated_intervals_complete": False,
            "soft_can_override_candidate": False,
            "test_evaluated": False,
            "test_unlocked": False,
            "final_epoch_sensitivity_affects_decision": False,
        },
        "bootstrap_settings": {"seed": BOOTSTRAP_SEED, "resamples": resamples, "scientific_resamples": BOOTSTRAP_RESAMPLES},
    }


def _write_outputs(output_dir: Path, report: dict[str, Any]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows_by_checkpoint = {"selected": {"paired": [], "bootstrap": []}, "final": {"paired": [], "bootstrap": []}}
    for checkpoint in ("selected", "final"):
        if checkpoint in report:
            rows_by_checkpoint[checkpoint]["paired"] = report[checkpoint]["paired"]
            rows_by_checkpoint[checkpoint]["bootstrap"] = [
                {"contrast": contrast, "role": CONTRASTS[contrast]["role"], "metric": metric, "bootstrap_seed": report[checkpoint]["bootstrap"]["bootstrap_seed"], "gated_interval": checkpoint == "selected" and contrast == "candidate_mean_minus_max" and any(gate["metric"] == metric and gate["requirement"] in {"delta_ci95_lower", "delta_ci95_upper"} for gate in report["decision"]["candidate_gates"]), **values}
                for contrast, metrics in report[checkpoint]["bootstrap"]["results"].items()
                for metric, values in metrics.items()
            ]
    json_path = output_dir / "pooling_report.json"
    markdown_path = output_dir / "report.md"
    paired_path = output_dir / "paired.csv"
    bootstrap_path = output_dir / "bootstrap.csv"
    final_paired_path = output_dir / "final_epoch_paired.csv"
    final_bootstrap_path = output_dir / "final_epoch_bootstrap.csv"
    _write_csv(paired_path, PAIRED_COLUMNS, rows_by_checkpoint["selected"]["paired"])
    _write_csv(bootstrap_path, BOOTSTRAP_COLUMNS, rows_by_checkpoint["selected"]["bootstrap"])
    _write_csv(final_paired_path, PAIRED_COLUMNS, rows_by_checkpoint["final"]["paired"])
    _write_csv(final_bootstrap_path, BOOTSTRAP_COLUMNS, rows_by_checkpoint["final"]["bootstrap"])
    _write_json(json_path, report)
    _write_markdown(markdown_path, report)
    manifest = _write_artifact_manifest(output_dir)
    return [json_path, markdown_path, paired_path, bootstrap_path, final_paired_path, final_bootstrap_path, manifest]


def write_pooling_comparison(
    study_manifest: str | Path,
    config_path: str | Path = "configs/experiments/boundaryvar-pooling.yaml",
    output_dir: str | Path | None = None,
    *,
    smoke: bool = False,
    resamples: int | None = None,
) -> list[Path]:
    protocol = load_pooling_config(config_path)
    scientific_resamples = int(protocol["evaluation"]["bootstrap"]["resamples"])
    _check(smoke or resamples is None, "Bootstrap resamples can be overridden only for explicit non-scientific smoke reporting")
    actual_resamples = scientific_resamples if resamples is None else resamples
    _check(isinstance(actual_resamples, int) and actual_resamples > 0, "Bootstrap resamples must be positive")
    destination = Path(output_dir or protocol["reporting"]["output_prefix"]).expanduser().resolve()
    try:
        study, cache = _load_study(study_manifest, protocol, smoke)
        audit = _audit_study(study, cache, protocol, smoke)
        selected_paired, selected_aggregates, selected_arms = _paired_results(study, "selected")
        selected_bootstrap = _match_cluster_bootstrap(study, "selected", selected_paired, actual_resamples, BOOTSTRAP_SEED)
        gates, intervals_complete = _gate_results(protocol, study, selected_aggregates, selected_bootstrap, actual_resamples)
        decision = _decision(protocol, audit, gates, intervals_complete, selected_bootstrap, smoke)
        final_paired, final_aggregates, final_arms = _paired_results(study, "final")
        final_bootstrap = _match_cluster_bootstrap(study, "final", final_paired, actual_resamples, BOOTSTRAP_SEED)
        report = {
            "format_version": 1,
            "experiment": protocol["experiment"],
            "scope": {
                "label": "PIPELINE VALIDATION ONLY" if smoke else "VALIDATION ONLY",
                "pipeline_validation_only": smoke,
                "test_evaluated": False,
                "test_unlocked": False,
                "probabilities": "Saved raw validation probabilities independently reproduced from best/final checkpoints within 1e-12",
                "historical_runs": "Excluded from all contrasts, gates, and bootstrap",
                "candidate_primary_soft_cannot_rescue": True,
            },
            "study": {key: value for key, value in study.items() if key != "runs"},
            "scientific_audit": audit,
            "runs": {f"{pooling}/{method}/seed-{seed}": _public_run(run) for (pooling, method, seed), run in sorted(study["runs"].items())},
            "selected": {
                "checkpoint": "best.safetensors",
                "paired": selected_paired,
                "aggregates": selected_aggregates,
                "arm_seed_aggregates": selected_arms,
                "bootstrap": selected_bootstrap,
            },
            "final": {
                "checkpoint": "final.safetensors",
                "sensitivity_only": True,
                "affects_decision": False,
                "paired": final_paired,
                "aggregates": final_aggregates,
                "arm_seed_aggregates": final_arms,
                "bootstrap": final_bootstrap,
            },
            "decision": decision,
            "bootstrap_settings": {
                "seed": BOOTSTRAP_SEED,
                "resamples": actual_resamples,
                "scientific_resamples": scientific_resamples,
                "shared_draws": "Selected and final analyses each use the same independent clean/severity-2 draw sequences from seed 20261212",
            },
        }
    except Exception as error:
        report = _failure_report(protocol, study_manifest, smoke, actual_resamples, error)
    return _write_outputs(destination, report)

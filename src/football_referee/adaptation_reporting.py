from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .adaptation_config import (
    ARMS,
    SEEDS,
    canonical_sha256,
    frozen_config_record,
    load_adaptation_config,
    sha256_file,
    write_json_atomic,
)
from .boundary_training import (
    BoundaryCache,
    load_and_validate_cache_provenance,
    load_boundary_cache,
)
from .pooling_reporting import (
    BOOTSTRAP_METRICS,
    METRIC_NAMES,
    _assert_close,
    _check,
    _cluster_statistics,
    _delta,
    _is_sha256,
    _mean,
    _metric_values,
    _nested,
    _prediction_metrics,
    _read_json,
    _read_predictions,
    _resampled_metric_arrays,
    _verify_recorded_metrics,
)

BOOTSTRAP_SEED = 20261213
BOOTSTRAP_RESAMPLES = 10000
ARTIFACT_NAMES = (
    "adaptation_report.json",
    "report.md",
    "paired.csv",
    "bootstrap.csv",
    "final_epoch_paired.csv",
    "final_epoch_bootstrap.csv",
)
PAIRED_COLUMNS = [
    "seed",
    "metric",
    "frozen",
    "adapted",
    "delta",
    "mean_delta_over_seeds",
    "frozen_selected_epoch",
    "adapted_selected_epoch",
    "frozen_run_dir",
    "adapted_run_dir",
]
BOOTSTRAP_COLUMNS = [
    "metric",
    "observed_mean_delta",
    "bootstrap_mean_delta",
    "lower_95",
    "upper_95",
    "resamples",
    "valid_resamples",
    "undefined_resamples",
    "complete",
    "constant_distribution",
    "bootstrap_seed",
    "matches",
    "actions_per_run_per_seed",
    "gated_interval",
]


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: row.get(column) for column in columns} for row in rows)


def _iso_timestamp(value: Any, name: str) -> datetime:
    _check(isinstance(value, str) and bool(value.strip()), f"Missing ISO timestamp: {name}")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"Invalid ISO timestamp for {name}: {value!r}") from error
    _check(parsed.tzinfo is not None and parsed.utcoffset() is not None, f"Timestamp must include a timezone: {name}")
    return parsed


def _finite_number(value: Any, name: str) -> float:
    _check(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)),
        f"{name} must be a finite non-boolean number",
    )
    return float(value)


def _maximum_absolute_error(value: Any, tolerance: float, name: str) -> float:
    error = _finite_number(value, name)
    _check(0.0 <= error <= tolerance, f"{name} must be in [0, {tolerance}]")
    return error


def _validate_peak_and_device(record: dict[str, Any], label: str) -> None:
    peak = record.get("peak_cuda_memory_bytes")
    _check(type(peak) is int and peak > 0, f"{label}: peak CUDA memory must be a positive non-boolean integer")
    device = record.get("compute_device")
    _check(isinstance(device, str) and "t4" in device.lower(), f"{label}: compute device must be an NVIDIA T4")


def _validate_run_compute(record: dict[str, Any], entry: dict[str, Any], label: str) -> None:
    _validate_peak_and_device(record, label)
    timings = record.get("timings")
    _check(isinstance(timings, dict), f"{label}: timings must be an object")
    for key in (
        "total_execution_seconds",
        "run_seconds_including_reload",
        "checkpoint_reload_seconds",
        "first_epoch_seconds",
        "first_epoch_training_seconds",
        "first_epoch_validation_seconds",
    ):
        _check(_finite_number(timings.get(key), f"{label} timings.{key}") >= 0.0, f"{label}: timings.{key} must be nonnegative")
    parity_seconds = timings.get("parity_seconds")
    if record.get("arm") == "adapted":
        _check(_finite_number(parity_seconds, f"{label} timings.parity_seconds") >= 0.0, f"{label}: parity seconds must be nonnegative")
    else:
        _check(parity_seconds is None, f"{label}: frozen arm must not record raw/cache parity time")
    epochs = timings.get("epochs")
    _check(isinstance(epochs, list) and len(epochs) == 8, f"{label}: timings must contain exactly eight epoch records")
    for index, epoch in enumerate(epochs, 1):
        _check(isinstance(epoch, dict) and type(epoch.get("epoch")) is int and epoch["epoch"] == index, f"{label}: invalid timing epoch {index}")
        for key in ("seconds", "training_seconds", "validation_seconds"):
            _check(_finite_number(epoch.get(key), f"{label} timings.epochs.{index}.{key}") >= 0.0, f"{label}: epoch {index} {key} must be nonnegative")
    started = _iso_timestamp(entry.get("started_at"), f"{label} manifest started_at")
    manifest_completed = _iso_timestamp(entry.get("completed_at"), f"{label} manifest completed_at")
    completed = _iso_timestamp(record.get("completed_at"), f"{label} run completed_at")
    _check(started <= completed <= manifest_completed, f"{label}: run completed_at falls outside its manifest run interval")


def _assert_metrics_close(observed: Any, recorded: Any, label: str, path: tuple[str, ...] = ()) -> None:
    _check(type(observed) is type(recorded) or (isinstance(observed, (dict, list)) and isinstance(recorded, type(observed))), f"{label}: metric structure differs at {'.'.join(path) or 'root'}")
    if isinstance(observed, dict):
        _check(set(observed) == set(recorded), f"{label}: metric keys differ at {'.'.join(path) or 'root'}")
        for key in observed:
            _assert_metrics_close(observed[key], recorded[key], label, (*path, key))
        return
    if isinstance(observed, list):
        _check(len(observed) == len(recorded), f"{label}: metric list length differs at {'.'.join(path)}")
        for index, (before, after) in enumerate(zip(observed, recorded)):
            _assert_metrics_close(before, after, label, (*path, str(index)))
        return
    if path and path[-1] in {"labels", "support", "matches", "class_support", "predicted_class_support", "confusion_matrix"}:
        _check(observed == recorded, f"{label}: discrete metric differs at {'.'.join(path)}")
    elif isinstance(observed, bool) or observed is None or isinstance(observed, (str, int)):
        _check(observed == recorded, f"{label}: non-float metric differs at {'.'.join(path)}")
    else:
        _assert_close(observed, recorded, f"{label} {'.'.join(path)}", tolerance=1e-8)


def _validate_reporting_protocol(protocol: dict[str, Any]) -> None:
    bootstrap = protocol["evaluation"]["bootstrap"]
    _check(bootstrap["seed"] == BOOTSTRAP_SEED, "Frozen adaptation bootstrap seed changed")
    _check(bootstrap["resamples"] == BOOTSTRAP_RESAMPLES, "Scientific adaptation bootstrap requires 10000 resamples")
    _check(
        bootstrap["required_valid_resamples_for_gated_intervals"] == BOOTSTRAP_RESAMPLES,
        "Every gated adaptation interval requires all 10000 resamples",
    )
    _check(bootstrap["undefined_policy"] == "Undefined remains null and makes a gated interval inconclusive", "Undefined policy changed")
    _check(tuple(protocol["reporting"]["artifacts"]) == (*ARTIFACT_NAMES, "artifact_manifest.json"), "Reporting artifact registry changed")
    _check(set(protocol["decision"]["candidate_gates"]) == set(BOOTSTRAP_METRICS), "Candidate gate registry differs from bootstrap metrics")
    _check(protocol["experiment"]["test_policy"] == "No test loading, features, predictions, or evaluation are permitted", "Test lock changed")


def _resolve_study_file(recorded: Any, study_root: Path, study_id: str, expected_relative: Path) -> tuple[Path, bool]:
    _check(isinstance(recorded, str) and bool(recorded.strip()), f"Missing explicit path for {expected_relative}")
    original = Path(recorded).expanduser()
    candidates = [original]
    if study_id in original.parts:
        index = original.parts.index(study_id)
        candidates.append(Path(*original.parts[index + 1 :]))
    if not original.is_absolute():
        candidates.append(original)
    expected = (study_root / expected_relative).resolve()
    for candidate in candidates:
        resolved = candidate.resolve() if candidate.is_absolute() else (study_root / candidate).resolve()
        if resolved == expected:
            return expected, resolved != original.resolve()
    raise ValueError(f"Recorded path does not resolve to the required study artifact {expected_relative}: {recorded}")


def _environment_signature(environment: dict[str, Any]) -> dict[str, Any]:
    return {key: environment.get(key) for key in ("python", "packages", "cuda_version", "gpu_name")}


def _validate_source(source: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    _check(source == expected, f"{label}: source provenance differs from the study")
    _check(isinstance(source.get("code_revision"), str) and bool(source["code_revision"]), f"{label}: source revision is missing")
    files = source.get("source_files_sha256")
    _check(isinstance(files, dict) and bool(files) and all(_is_sha256(value) for value in files.values()), f"{label}: source hashes are incomplete")
    fingerprint = canonical_sha256({"code_revision": source["code_revision"], "source_files_sha256": files})
    _check(source.get("source_fingerprint_sha256") == fingerprint, f"{label}: source fingerprint is invalid")


def _validate_data_audit(audit: dict[str, Any], protocol: dict[str, Any], label: str) -> None:
    _check(audit.get("test_accessed") is False, f"{label}: data audit does not exclude test access")
    _check(audit.get("train_validation_match_overlap") == [], f"{label}: train/validation match leakage")
    _check(audit.get("fit_calibration_match_overlap") == [], f"{label}: fit/calibration match leakage")
    _check(audit.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration data was used")
    _check(audit.get("between_supervised_actions") == 0, f"{label}: Between actions received supervision")
    _check(audit.get("fit_match_fingerprint") == protocol["data"]["fit_match_fingerprint"], f"{label}: fit partition differs")
    _check(audit.get("calibration_match_fingerprint") == protocol["data"]["calibration_match_fingerprint"], f"{label}: calibration partition differs")
    for split in ("train", "validation"):
        recorded = _nested(audit, split)
        _check(isinstance(recorded, dict), f"{label}: missing {split} data audit")
        _check(_nested(recorded, "manifest", "sha256") == protocol["data"]["sha256"][f"{split}_manifest"], f"{label}: {split} manifest hash differs")
        _check(_nested(recorded, "cache", "sha256") == protocol["data"]["sha256"][f"{split}_cache"], f"{label}: {split} cache hash differs")
        _check(_is_sha256(recorded.get("static_identity_fingerprint")), f"{label}: invalid {split} static identity fingerprint")


def _validate_mask_audit(audit: dict[str, Any], label: str) -> None:
    _check(audit.get("all_invalid_rejected") is True, f"{label}: all-invalid actions were not rejected")
    errors = audit.get("maximum_absolute_errors")
    _check(isinstance(errors, dict) and set(errors) == {"offence", "sanction", "singleton_offence", "singleton_sanction"}, f"{label}: incomplete mask audit")
    for name, value in errors.items():
        _maximum_absolute_error(value, 1e-6, f"{label} mask {name}")


def _load_run(
    entry: dict[str, Any],
    manifest_path: Path,
    study: dict[str, Any],
    cache: BoundaryCache,
    protocol: dict[str, Any],
    expected_frozen: dict[str, Any],
) -> dict[str, Any]:
    arm = entry.get("arm")
    seed = entry.get("seed")
    label = f"{arm}/seed-{seed}"
    _check(arm in ARMS and seed in SEEDS, f"{label}: invalid manifest identity")
    _check(entry.get("status") == "completed" and entry.get("error") is None, f"{label}: run is not complete")
    study_root = manifest_path.parent.resolve()
    relative = Path("runs") / f"seed-{seed}" / arm
    run_path, relocated = _resolve_study_file(entry.get("run_dir"), study_root, study["study_id"], relative)
    record = _read_json(run_path / "run.json")
    _check(sha256_file(run_path / "run.json") == entry.get("run_sha256"), f"{label}: run.json differs from the manifest hash")
    _check(record.get("format_version") == 1 and record.get("status") == "completed", f"{label}: invalid run record")
    _check(record.get("arm") == arm and record.get("seed") == seed and record.get("mode") == "science", f"{label}: run identity/mode differs")
    _check(record.get("pipeline_validation_only") is False and record.get("scientific_reuse_forbidden") is False, f"{label}: smoke run is not scientific evidence")
    _check(record.get("test_evaluated") is False and record.get("best_checkpoint_restored") is True, f"{label}: test/checkpoint restoration audit failed")
    _check(record.get("final_epoch") == protocol["training"]["epochs"], f"{label}: final epoch differs from eight")
    _validate_run_compute(record, entry, label)
    _check(record.get("frozen_config") == {key: value for key, value in expected_frozen.items() if key != "config"}, f"{label}: frozen config binding differs")
    frozen = _read_json(run_path / "frozen_config.json")
    _check(frozen == expected_frozen, f"{label}: saved frozen config differs from the immutable protocol")
    source = _read_json(run_path / "source.json")
    _validate_source(record.get("source", {}), study["source"], label)
    _validate_source(source, study["source"], label)
    environment = _read_json(run_path / "environment.json")
    _check(record.get("environment_signature") == study.get("environment_signature") == _environment_signature(environment), f"{label}: environment signature differs")
    data_audit = _read_json(run_path / "data_audit.json")
    _validate_data_audit(data_audit, protocol, label)
    caches = record.get("caches", {})
    for split in ("train", "validation"):
        recorded_cache = caches.get(split, {})
        _check(recorded_cache.get("sha256") == protocol["data"]["sha256"][f"{split}_cache"], f"{label}: {split} cache differs from protocol")
        _check(recorded_cache.get("complete") is True and recorded_cache.get("partial") is False and recorded_cache.get("smoke_cache") is False, f"{label}: {split} cache is incomplete or smoke")
        _check(recorded_cache.get("sha256") == _nested(data_audit, split, "cache", "sha256"), f"{label}: {split} cache provenance differs")
    _check(caches.get("validation", {}).get("sha256") == cache.sha256 and caches["validation"].get("actions") == len(cache), f"{label}: actual validation cache differs")

    shared = study["shared_heads"][str(seed)]
    head_path, _ = _resolve_study_file(shared.get("path"), study_root, study["study_id"], Path("shared") / f"seed-{seed}" / "initial_head.safetensors")
    _check(sha256_file(head_path) == shared.get("file_sha256") == _nested(record, "initial_head", "sha256"), f"{label}: shared initial head file hash differs")
    _check(_is_sha256(shared.get("parameter_sha256")) and shared["parameter_sha256"] == entry.get("initial_head_parameter_sha256") == _nested(record, "initial_head", "parameter_sha256"), f"{label}: shared initial head parameter hash differs")
    provenance = _read_json(run_path / "training_provenance.json")
    _check(record.get("training_provenance") == provenance == entry.get("training_provenance"), f"{label}: training provenance records differ")
    _check(provenance.get("initial_head_parameter_sha256") == shared["parameter_sha256"], f"{label}: initial head provenance differs")
    _check(_is_sha256(provenance.get("initial_backbone_parameter_sha256")), f"{label}: initial backbone hash is missing")
    _check(provenance.get("optimizer_steps") == 1144 and provenance.get("skipped_optimizer_steps") == 0, f"{label}: optimizer-step audit failed")
    _check(provenance.get("microbatch_size") == 1 and provenance.get("gradient_accumulation_steps") == 16, f"{label}: accumulation protocol differs")
    _check(provenance.get("loss_reduction") == "sum supervised action NLL / effective-batch supervised count", f"{label}: loss reduction differs")
    _check(provenance.get("scheduler") == "constant" and provenance.get("gradient_clipping") == "none", f"{label}: optimizer protocol differs")
    _check(provenance.get("calibration_actions_used") == 0, f"{label}: calibration actions were used")
    _check(provenance.get("checkpoint_reload_reproduced") is True, f"{label}: selected checkpoint reload was not reproduced")
    _maximum_absolute_error(provenance.get("checkpoint_reload_maximum_probability_error"), 1e-12, f"{label} checkpoint reload maximum probability error")
    _check(provenance.get("maximum_view_observed") is True and provenance.get("maximum_view_count") == 4, f"{label}: maximum-view audit failed")
    if arm == "adapted":
        _check(provenance.get("backbone_gradient_observed") is True and provenance.get("backbone_changed") is True, f"{label}: adapted backbone did not train")
        _check(provenance.get("valid_view_gradient_actions") == 2288 * 8, f"{label}: adapted action gradient count differs")
        _check(provenance.get("valid_view_gradient_views") == 5186 * 8, f"{label}: adapted view gradient count differs")
    else:
        _check(provenance.get("backbone_gradient_observed") is False and provenance.get("backbone_changed") is False, f"{label}: frozen backbone changed or received gradients")
        _check(provenance.get("valid_view_gradient_actions") == 0 and provenance.get("valid_view_gradient_views") == 0, f"{label}: frozen arm reports backbone gradients")

    action_order = _read_json_list(run_path / "action_order.json", label)
    dropout_events = _read_json_list(run_path / "dropout_events.json", label)
    accumulation = _read_json_list(run_path / "accumulation_boundaries.json", label)
    _check(len(action_order) == provenance.get("action_order_records") == 1144, f"{label}: action-order records incomplete")
    _check(len(dropout_events) == provenance.get("head_dropout_events") == 2288 * 8, f"{label}: dropout records incomplete")
    _check(len(accumulation) == provenance.get("accumulation_boundaries") == 1144, f"{label}: accumulation records incomplete")
    _check(provenance.get("action_order_fingerprint") == canonical_sha256(action_order), f"{label}: action-order fingerprint differs")
    _check(provenance.get("head_dropout_fingerprint") == canonical_sha256(dropout_events), f"{label}: dropout fingerprint differs")
    accumulation_identity = [{key: value for key, value in item.items() if key not in {"microbatch_loss_sum", "previous_scale", "new_scale"}} for item in accumulation]
    _check(provenance.get("accumulation_boundary_fingerprint") == canonical_sha256(accumulation_identity), f"{label}: accumulation fingerprint differs")
    for index, item in enumerate(accumulation, 1):
        _check(item.get("global_step") == index and item.get("actions") == 16, f"{label}: invalid accumulation boundary {index}")
        _check(isinstance(item.get("supervised_actions"), int) and 0 <= item["supervised_actions"] <= 16, f"{label}: invalid supervised count at step {index}")
        _check(isinstance(item.get("microbatch_loss_sum"), (int, float)) and math.isfinite(float(item["microbatch_loss_sum"])), f"{label}: non-finite loss at step {index}")
        if arm == "adapted":
            _check(all(isinstance(item.get(key), (int, float)) and math.isfinite(float(item[key])) for key in ("previous_scale", "new_scale")), f"{label}: invalid scaler record at step {index}")
        else:
            _check(item.get("previous_scale") is None and item.get("new_scale") is None, f"{label}: frozen scaler record is populated")

    mask_audit = _read_json(run_path / "mask_audit.json")
    _validate_mask_audit(mask_audit, label)
    parity = None
    if arm == "adapted":
        parity = _read_json(run_path / "raw_cache_parity.json")
        _check(parity.get("passed") is True and parity.get("kind") == "implementation_parity_audit_not_performance", f"{label}: raw/cache parity failed")
        _check(parity.get("validation_actions") == 410 and parity.get("validation_views") == 968, f"{label}: parity cohort is incomplete")
        for key in ("maximum_absolute_embedding_error", "maximum_absolute_joint_probability_error", "maximum_absolute_singleton_embedding_error", "maximum_absolute_singleton_joint_probability_error"):
            _maximum_absolute_error(parity.get(key), 1e-5, f"{label} raw/cache parity {key}")

    history_record = _read_json(run_path / "history.json")
    _check(history_record.get("arm") == arm and history_record.get("seed") == seed, f"{label}: history identity differs")
    history = history_record.get("epochs")
    _check(isinstance(history, list) and len(history) == 8 and [item.get("epoch") for item in history] == list(range(1, 9)), f"{label}: eight-epoch history is incomplete")
    selection_values = []
    for epoch_index, item in enumerate(history, 1):
        _check(item.get("optimizer_steps") == 143 and item.get("global_optimizer_steps") == epoch_index * 143, f"{label}: epoch {epoch_index} optimizer steps differ")
        _check(item.get("train_supervised_actions") == 2214, f"{label}: epoch {epoch_index} supervised count differs")
        value = _nested(item, "validation", "validation_severity_2_joint_candidate_nll")
        _check(isinstance(value, (int, float)) and math.isfinite(float(value)), f"{label}: epoch {epoch_index} selection NLL is invalid")
        selection_values.append(float(value))
        if arm == "frozen":
            _check(item.get("backbone_parameter_sha256") == provenance["initial_backbone_parameter_sha256"] and item.get("backbone_changed_from_initial") is False, f"{label}: frozen backbone changed at epoch {epoch_index}")
        else:
            _check(item.get("backbone_changed_from_initial") is True, f"{label}: adapted backbone unchanged at epoch {epoch_index}")
    best_epoch = min(range(8), key=lambda index: selection_values[index]) + 1
    _check(record.get("best_epoch") == best_epoch, f"{label}: selected epoch is not the earliest minimum")
    selection_state = _read_json(run_path / "selection_state.json")
    _check(selection_state.get("best_epoch") == best_epoch and selection_state.get("tie_rule") == "earliest_strict_improvement", f"{label}: selection state differs")
    _assert_close(selection_state.get("best_nll"), selection_values[best_epoch - 1], f"{label} selection NLL")
    best_metrics = _read_json(run_path / "best_metrics.json")
    final_metrics = _read_json(run_path / "final_metrics.json")
    _check(record.get("metrics") == {"selected": best_metrics, "final": final_metrics}, f"{label}: embedded metrics differ")
    selected_history_metrics = history[best_epoch - 1].get("validation")
    _assert_close(
        _nested(best_metrics, "validation_severity_2_joint_candidate_nll"),
        _nested(selected_history_metrics, "validation_severity_2_joint_candidate_nll"),
        f"{label} selected reload selection NLL",
    )
    _assert_metrics_close(best_metrics, selected_history_metrics, f"{label} selected reload metrics")
    _check(history[-1].get("validation") == final_metrics, f"{label}: final history and saved metrics differ")

    checkpoint_provenance = _read_json(run_path / "checkpoint_provenance.json")
    _check(checkpoint_provenance.get("backbone") == protocol["model"]["backbone"], f"{label}: backbone identity differs")
    _check(_nested(checkpoint_provenance, "selected", "epoch") == best_epoch and _nested(checkpoint_provenance, "selected", "path") == "best.safetensors", f"{label}: selected checkpoint provenance differs")
    _check(_nested(checkpoint_provenance, "final", "epoch") == 8 and _nested(checkpoint_provenance, "final", "path") == "final.safetensors" and _nested(checkpoint_provenance, "final", "role") == "sensitivity_only", f"{label}: final checkpoint provenance differs")
    _assert_close(_nested(checkpoint_provenance, "selected", "selection_nll"), selection_values[best_epoch - 1], f"{label} checkpoint selection NLL")
    _check(sha256_file(run_path / "best.safetensors") == _nested(checkpoint_provenance, "selected", "sha256"), f"{label}: selected checkpoint hash differs")
    _check(sha256_file(run_path / "final.safetensors") == _nested(checkpoint_provenance, "final", "sha256"), f"{label}: final checkpoint hash differs")

    predictions_by_checkpoint = {}
    metrics_by_checkpoint = {}
    values_by_checkpoint = {}
    improvement_epochs = []
    running_best = math.inf
    for item in history:
        value = float(_nested(item, "validation", "validation_severity_2_joint_candidate_nll"))
        if value < running_best:
            improvement_epochs.append(int(item["epoch"]))
            running_best = value
    _check(best_epoch in improvement_epochs, f"{label}: selected epoch has no saved improvement")
    for epoch in improvement_epochs:
        epoch_metrics = _read_json(run_path / "selected_epochs" / f"epoch-{epoch}.metrics.json")
        _check(epoch_metrics == history[epoch - 1]["validation"], f"{label}: epoch-{epoch} selected metrics differ")
        _check((run_path / "selected_epochs" / f"epoch-{epoch}.safetensors").is_file(), f"{label}: epoch-{epoch} checkpoint missing")
        saved = np.load(run_path / "selected_epochs" / f"epoch-{epoch}.probabilities.npy", allow_pickle=False)
        _check(saved.shape == (len(cache), 4) and np.isfinite(saved).all(), f"{label}: epoch-{epoch} probabilities invalid")
        if epoch == best_epoch:
            selected_saved = saved
    for checkpoint_kind, filename, recorded_metrics in (("selected", "predictions.csv", best_metrics), ("final", "final_predictions.csv", final_metrics)):
        predictions = _read_predictions(run_path / filename, cache)
        metrics = _prediction_metrics(predictions)
        _verify_recorded_metrics(metrics, recorded_metrics, f"{label} {checkpoint_kind}")
        probabilities = np.stack([row["probabilities"] for row in predictions["rows"]])
        if checkpoint_kind == "selected":
            _check(float(np.max(np.abs(probabilities - selected_saved), initial=0.0)) <= 1e-12, f"{label}: selected CSV and NPY probabilities differ")
        predictions_by_checkpoint[checkpoint_kind] = predictions
        metrics_by_checkpoint[checkpoint_kind] = metrics
        values_by_checkpoint[checkpoint_kind] = _metric_values(metrics)
    _check(predictions_by_checkpoint["selected"]["signature"] == predictions_by_checkpoint["final"]["signature"], f"{label}: selected/final static prediction signatures differ")

    artifact_relative_paths = [
        "run.json", "frozen_config.json", "source.json", "environment.json", "data_audit.json", "mask_audit.json",
        "training_provenance.json", "action_order.json", "dropout_events.json", "accumulation_boundaries.json",
        "history.json", "selection_state.json", "best_metrics.json", "final_metrics.json", "checkpoint_provenance.json",
        "best.safetensors", "final.safetensors", "predictions.csv", "final_predictions.csv",
        *(f"selected_epochs/epoch-{epoch}.{suffix}" for epoch in improvement_epochs for suffix in ("safetensors", "probabilities.npy", "metrics.json")),
    ]
    if arm == "adapted":
        artifact_relative_paths.append("raw_cache_parity.json")
    artifacts = {name: sha256_file(run_path / name) for name in artifact_relative_paths}
    return {
        "arm": arm,
        "seed": seed,
        "run_path": str(run_path),
        "path_relocated": relocated,
        "best_epoch": best_epoch,
        "final_epoch": 8,
        "source": source,
        "environment": {key: value for key, value in environment.items() if key != "captured_at"},
        "data_audit": data_audit,
        "training_provenance": provenance,
        "checkpoint_provenance": checkpoint_provenance,
        "history": history,
        "action_order": action_order,
        "dropout_events": dropout_events,
        "accumulation_identity": accumulation_identity,
        "mask_audit": mask_audit,
        "raw_cache_parity": parity,
        "predictions": predictions_by_checkpoint,
        "metrics": metrics_by_checkpoint,
        "metric_values": values_by_checkpoint,
        "artifacts": artifacts,
        "timings": record.get("timings"),
        "peak_cuda_memory_bytes": record.get("peak_cuda_memory_bytes"),
        "compute_device": record.get("compute_device"),
        "completed_at": record.get("completed_at"),
    }


def _read_json_list(path: Path, label: str) -> list[dict[str, Any]]:
    _check(path.is_file(), f"{label}: required JSON list is missing: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label}: unreadable JSON list {path}: {error}") from error
    _check(isinstance(value, list) and all(isinstance(item, dict) for item in value), f"{label}: expected a list of objects: {path}")
    return value


def _load_study(manifest_path_value: str | Path, protocol: dict[str, Any]) -> tuple[dict[str, Any], BoundaryCache]:
    manifest_path = Path(manifest_path_value).expanduser().resolve()
    study = _read_json(manifest_path)
    _check(study.get("format_version") == 1 and study.get("experiment") == "boundaryvar-adapt", "Unexpected adaptation study manifest")
    _check(study.get("status") == "completed" and study.get("completed_at"), "Adaptation study is not complete")
    _check(study.get("test_evaluated") is False and study.get("pipeline_validation_only") is False, "Study must be scientific and validation-only")
    _check(isinstance(study.get("study_id"), str) and study["study_id"].startswith("boundaryvar-adapt-study-"), "Unexpected adaptation study ID")
    study_started = _iso_timestamp(study.get("started_at"), "study started_at")
    study_completed = _iso_timestamp(study.get("completed_at"), "study completed_at")
    _check(study_started <= study_completed, "Study started_at is after completed_at")
    actual_hours = study.get("actual_total_t4_hours")
    _check(isinstance(actual_hours, (int, float)) and math.isfinite(float(actual_hours)) and 0.0 <= float(actual_hours) <= 48.0, "Study compute usage is invalid or exceeds the hard cap")
    expected_frozen = frozen_config_record(protocol)
    expected_binding = {key: value for key, value in expected_frozen.items() if key != "config"}
    _check(study.get("frozen_config") == expected_binding, "Study frozen-config binding differs from the immutable protocol")
    _validate_source(study.get("source", {}), study.get("source", {}), "study")
    _check(study.get("source", {}).get("source_fingerprint_sha256") and study.get("environment_signature"), "Study source/environment provenance missing")
    _check(study.get("hard_total_t4_hours") == 48.0, "Study hard compute cap differs")
    _check(set(study.get("shared_heads", {})) == {str(seed) for seed in SEEDS}, "Study must contain exactly three shared heads")
    entries = study.get("runs")
    _check(isinstance(entries, list) and len(entries) == 6, "Manifest must explicitly contain exactly six runs")
    expected_identities = [(seed, arm) for seed in SEEDS for arm in ARMS]
    _check([(entry.get("seed"), entry.get("arm")) for entry in entries] == expected_identities, "Manifest arm/seed order differs from the frozen six-run protocol")
    previous_completed = study_started
    for entry in entries:
        label = f"{entry.get('arm')}/seed-{entry.get('seed')}"
        started = _iso_timestamp(entry.get("started_at"), f"{label} started_at")
        completed = _iso_timestamp(entry.get("completed_at"), f"{label} completed_at")
        _check(previous_completed <= started <= completed <= study_completed, f"{label}: run timestamps are outside the sequential fresh-study interval")
        previous_completed = completed
    _check(len({entry.get("run_dir") for entry in entries}) == 6, "Manifest contains duplicate run paths")
    pair_audits = study.get("pair_audits")
    _check(isinstance(pair_audits, list) and len(pair_audits) == 3 and [item.get("seed") for item in pair_audits] == list(SEEDS), "Manifest pair audits are incomplete")
    _check(all(item.get("matched") is True and item.get("status") == "passed" and all(item.get("checks", {}).values()) for item in pair_audits), "Manifest pair audits failed")

    cache = load_boundary_cache(protocol["data"]["validation_cache"])
    load_and_validate_cache_provenance(cache, "validation")
    _check(cache.provenance_complete and not cache.smoke_cache, "Validation cache is partial or incomplete")
    _check(cache.sha256 == protocol["data"]["sha256"]["validation_cache"], "Actual validation cache differs from immutable protocol")
    runs = {(entry["arm"], int(entry["seed"])): _load_run(entry, manifest_path, study, cache, protocol, expected_frozen) for entry in entries}
    return {
        "study_id": study["study_id"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "source": study["source"],
        "environment_signature": study["environment_signature"],
        "actual_total_t4_hours": float(actual_hours),
        "compute_approval": study.get("compute_approval"),
        "runs": runs,
    }, cache


def _audit_study(study: dict[str, Any], cache: BoundaryCache, protocol: dict[str, Any]) -> dict[str, Any]:
    runs = list(study["runs"].values())
    reference = runs[0]
    for run in runs:
        _validate_peak_and_device(run, f"{run['arm']}/seed-{run['seed']}")
    for run in runs[1:]:
        label = f"{run['arm']}/seed-{run['seed']}"
        _check(run["environment"] == reference["environment"], f"Environment differs for {label}")
        _check(run["data_audit"] == reference["data_audit"], f"Data audit differs for {label}")
        _check(run["training_provenance"]["initial_backbone_parameter_sha256"] == reference["training_provenance"]["initial_backbone_parameter_sha256"], f"Initial backbone differs for {label}")
        _check(run["predictions"]["selected"]["signature"] == reference["predictions"]["selected"]["signature"], f"Static selected predictions differ for {label}")
        _check(run["predictions"]["final"]["signature"] == reference["predictions"]["final"]["signature"], f"Static final predictions differ for {label}")
    pairing = []
    for seed in SEEDS:
        frozen = study["runs"][("frozen", seed)]
        adapted = study["runs"][("adapted", seed)]
        before = frozen["training_provenance"]
        after = adapted["training_provenance"]
        checks = {
            "initial_head_parameter_sha256": before["initial_head_parameter_sha256"] == after["initial_head_parameter_sha256"],
            "action_order_fingerprint": before["action_order_fingerprint"] == after["action_order_fingerprint"],
            "accumulation_boundary_fingerprint": before["accumulation_boundary_fingerprint"] == after["accumulation_boundary_fingerprint"],
            "head_dropout_fingerprint": before["head_dropout_fingerprint"] == after["head_dropout_fingerprint"],
            "optimizer_steps": before["optimizer_steps"] == after["optimizer_steps"] == 1144,
            "skipped_optimizer_steps": before["skipped_optimizer_steps"] == after["skipped_optimizer_steps"] == 0,
        }
        _check(all(checks.values()), f"Pairing audit failed for seed {seed}")
        _check(frozen["action_order"] == adapted["action_order"] and frozen["dropout_events"] == adapted["dropout_events"] and frozen["accumulation_identity"] == adapted["accumulation_identity"], f"Detailed pair records differ for seed {seed}")
        pairing.append({"seed": seed, "checks": checks, "matched": True})
    metrics = reference["metrics"]["selected"]
    supports = {
        "all": {"actions": len(cache), "matches": len({str(value) for value in cache["match_ids"].tolist()}), "valid_views": int(cache["view_mask"].sum())},
        "clean": {"actions": metrics["clean"]["support"], "matches": metrics["clean"]["matches"], "no_offence": metrics["clean"]["joint"]["class_support"]["No Offence"], "offence": metrics["clean"]["support"] - metrics["clean"]["joint"]["class_support"]["No Offence"]},
        "severity_2": {"actions": metrics["severity_2"]["support"], "matches": metrics["severity_2"]["matches"]},
        "severity_4": {"actions": metrics["severity_4"]["support"], "matches": metrics["severity_4"]["matches"]},
        "between": {"actions": metrics["between"]["support"], "matches": metrics["between"]["matches"]},
    }
    expected = protocol["data"]["expected_counts"]["validation"]
    _check(supports == {"all": expected["all"], "clean": expected["clean"], "severity_2": expected["severity_2"], "severity_4": expected["severity_4"], "between": {key: value for key, value in expected["between"].items() if key != "gradient"}}, f"Validation supports differ from frozen protocol: {supports}")
    return {
        "status": "passed",
        "completed_runs": 6,
        "fresh_runs_in_one_manifest": True,
        "historical_substitutions": False,
        "test_evaluated": False,
        "code_revision": reference["source"]["code_revision"],
        "source_fingerprint_sha256": reference["source"]["source_fingerprint_sha256"],
        "source_config_sha256": frozen_config_record(protocol)["source_config_sha256"],
        "canonical_config_sha256": frozen_config_record(protocol)["canonical_config_sha256"],
        "cache_sha256": {name: reference["data_audit"][name]["cache"]["sha256"] for name in ("train", "validation")},
        "fit_match_fingerprint": reference["data_audit"]["fit_match_fingerprint"],
        "calibration_match_fingerprint": reference["data_audit"]["calibration_match_fingerprint"],
        "static_prediction_signatures_identical_selected_and_final": True,
        "checkpoint_selection": "Earliest strict minimum of raw validation severity-2 candidate NLL; selected checkpoint restored; final epoch is sensitivity only",
        "pairing": pairing,
        "supports": supports,
        "compute": {"actual_total_t4_hours": study["actual_total_t4_hours"], "hard_total_t4_hours": 48.0},
    }


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    public = {key: value for key, value in run.items() if key not in {"predictions", "action_order", "dropout_events", "accumulation_identity"}}
    public["predictions"] = {checkpoint: {"path": value["path"], "sha256": value["sha256"]} for checkpoint, value in run["predictions"].items()}
    return public


def _paired_results(study: dict[str, Any], checkpoint: str) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    paired = []
    for seed in SEEDS:
        frozen = study["runs"][("frozen", seed)]
        adapted = study["runs"][("adapted", seed)]
        for metric in METRIC_NAMES:
            before = frozen["metric_values"][checkpoint][metric]
            after = adapted["metric_values"][checkpoint][metric]
            paired.append({
                "seed": seed,
                "metric": metric,
                "frozen": before,
                "adapted": after,
                "delta": _delta(after, before),
                "frozen_selected_epoch": frozen["best_epoch"] if checkpoint == "selected" else 8,
                "adapted_selected_epoch": adapted["best_epoch"] if checkpoint == "selected" else 8,
                "frozen_run_dir": frozen["run_path"],
                "adapted_run_dir": adapted["run_path"],
            })
    aggregates = {}
    for metric in METRIC_NAMES:
        rows = [row for row in paired if row["metric"] == metric]
        aggregates[metric] = {
            "frozen_mean": _mean([row["frozen"] for row in rows]),
            "adapted_mean": _mean([row["adapted"] for row in rows]),
            "delta_mean": _mean([row["delta"] for row in rows]),
            "per_seed_delta": {str(row["seed"]): row["delta"] for row in rows},
            "per_seed_frozen": {str(row["seed"]): row["frozen"] for row in rows},
            "per_seed_adapted": {str(row["seed"]): row["adapted"] for row in rows},
        }
        for row in rows:
            row["mean_delta_over_seeds"] = aggregates[metric]["delta_mean"]
    arms = {}
    for arm in ARMS:
        selected = [study["runs"][(arm, seed)] for seed in SEEDS]
        arms[arm] = {
            "seeds": list(SEEDS),
            "selected_epochs": [run["best_epoch"] if checkpoint == "selected" else 8 for run in selected],
            "metrics": {metric: _mean([run["metric_values"][checkpoint][metric] for run in selected]) for metric in METRIC_NAMES},
        }
    return paired, aggregates, arms


def _bootstrap_draws(clean_matches: list[str], severity_matches: list[str], resamples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    clean = np.empty((resamples, len(clean_matches)), dtype=np.int64)
    severity = np.empty((resamples, len(severity_matches)), dtype=np.int64)
    for replicate in range(resamples):
        clean[replicate] = np.bincount(rng.integers(0, len(clean_matches), size=len(clean_matches)), minlength=len(clean_matches))
        severity[replicate] = np.bincount(rng.integers(0, len(severity_matches), size=len(severity_matches)), minlength=len(severity_matches))
    return clean, severity


def _match_cluster_bootstrap(
    study: dict[str, Any],
    checkpoint: str,
    paired: list[dict[str, Any]],
    resamples: int,
    draws: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    reference = study["runs"][("frozen", SEEDS[0])]["predictions"][checkpoint]["rows"]
    clean_matches = sorted({row["match_id"] for row in reference if row["cohort"] == "clean"})
    severity_matches = sorted({row["match_id"] for row in reference if row["cohort"] == "severity_2" and row["candidate_nll"] is not None})
    _check(clean_matches and severity_matches, "Bootstrap requires non-empty clean and severity-2 match cohorts")
    clean_multiplicities, severity_multiplicities = draws if draws is not None else _bootstrap_draws(clean_matches, severity_matches, resamples, BOOTSTRAP_SEED)
    _check(clean_multiplicities.shape == (resamples, len(clean_matches)) and severity_multiplicities.shape == (resamples, len(severity_matches)), "Shared bootstrap draw shapes differ from cohort sizes")
    arrays = {
        key: _resampled_metric_arrays(_cluster_statistics(run, checkpoint, clean_matches, severity_matches), clean_multiplicities, severity_multiplicities)
        for key, run in study["runs"].items()
    }
    results = {}
    for metric in BOOTSTRAP_METRICS:
        seed_deltas = [arrays[("adapted", seed)][metric] - arrays[("frozen", seed)][metric] for seed in SEEDS]
        replicates = np.mean(np.stack(seed_deltas, axis=0), axis=0)
        valid = replicates[np.isfinite(replicates)]
        observed = _mean([row["delta"] for row in paired if row["metric"] == metric])
        record = {
            "observed_mean_delta": observed,
            "resamples": resamples,
            "valid_resamples": int(valid.size),
            "undefined_resamples": int(resamples - valid.size),
            "complete": bool(valid.size == resamples),
            "matches": len(severity_matches) if metric.startswith("severity_2_") else len(clean_matches),
            "actions_per_run_per_seed": sum(1 for row in reference if row["cohort"] == "severity_2" and row["candidate_nll"] is not None) if metric.startswith("severity_2_") else sum(1 for row in reference if row["cohort"] == "clean"),
            "status": "computed" if valid.size else "undefined",
            "bootstrap_mean_delta": None,
            "lower_95": None,
            "upper_95": None,
            "constant_distribution": None,
        }
        if valid.size:
            lower, upper = np.percentile(valid, [2.5, 97.5])
            record.update(bootstrap_mean_delta=float(np.mean(valid)), lower_95=float(lower), upper_95=float(upper), constant_distribution=bool(np.all(valid == valid[0])))
        results[metric] = record
    return {
        "method": "paired validation match-cluster percentile bootstrap",
        "interval": "95% percentile over valid replicates; gated intervals additionally require zero undefined replicates",
        "resamples": resamples,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "seed_aggregation": "Compute adapted-minus-frozen separately within each seed on shared draws, then average the three seed-level deltas",
        "sampling": "Independent clean and severity-2 match draws; each draw is shared across both arms and all three seeds, with all actions and duplicate match multiplicities retained",
        "undefined_policy": "Undefined values remain null and are counted, never converted to zero; any undefined replicate makes a gated interval inconclusive",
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


def _gate_results(protocol: dict[str, Any], study: dict[str, Any], aggregates: dict[str, Any], bootstrap: dict[str, Any]) -> tuple[list[dict[str, Any]], bool]:
    results = []
    intervals_complete = True
    for metric, requirements in protocol["decision"]["candidate_gates"].items():
        for requirement, rule in requirements.items():
            operator, target = next(iter(rule.items()))
            if requirement == "adapted_value_each_seed":
                observed: Any = [study["runs"][("adapted", seed)]["metric_values"]["selected"][metric] for seed in SEEDS]
                comparisons = [_compare(value, operator, target) for value in observed]
                passed = all(value is True for value in comparisons) if all(value is not None for value in comparisons) else None
            elif requirement == "per_seed_delta":
                observed = [aggregates[metric]["per_seed_delta"][str(seed)] for seed in SEEDS]
                comparisons = [_compare(value, operator, target) for value in observed]
                passed = all(value is True for value in comparisons) if all(value is not None for value in comparisons) else None
            elif requirement == "delta_mean_over_seeds":
                observed = aggregates[metric]["delta_mean"]
                passed = _compare(observed, operator, target)
            elif requirement in {"delta_ci95_lower", "delta_ci95_upper"}:
                interval = bootstrap["results"][metric]
                complete = interval["valid_resamples"] == BOOTSTRAP_RESAMPLES and interval["undefined_resamples"] == 0
                intervals_complete = intervals_complete and complete
                observed = interval["lower_95"] if requirement.endswith("lower") else interval["upper_95"]
                passed = _compare(observed, operator, target) if complete else None
            else:
                raise ValueError(f"Unsupported frozen gate requirement: {requirement}")
            results.append({"metric": metric, "requirement": requirement, "operator": operator, "target": target, "observed": observed, "status": "passed" if passed is True else "failed" if passed is False else "incomplete", "passed": passed})
    return results, intervals_complete


def _decision(protocol: dict[str, Any], gates: list[dict[str, Any]], intervals_complete: bool) -> dict[str, Any]:
    if not intervals_complete or any(gate["passed"] is None for gate in gates):
        status = "inconclusive"
        reason = "Audit or required gated-bootstrap incompleteness takes precedence over performance gates"
    elif any(gate["passed"] is False for gate in gates):
        status = "rejected"
        reason = "At least one candidate performance gate failed under valid six-run audits"
    else:
        status = "passed"
        reason = "All candidate gates passed; final-protocol review only"
    precedence = protocol["decision"]["audit_precedence"]
    return {
        "status": status,
        "reason": reason,
        "precedence": precedence if isinstance(precedence, list) else [precedence],
        "candidate_gates": gates,
        "all_candidate_gates_passed": all(gate["passed"] is True for gate in gates),
        "gated_intervals_require_all_resamples": True,
        "gated_intervals_complete": intervals_complete,
        "passing_unlocks": "final_protocol_review_only",
        "test_evaluated": False,
        "test_unlocked": False,
        "final_epoch_sensitivity_affects_decision": False,
    }


def _incomplete_gates(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"metric": metric, "requirement": requirement, "operator": next(iter(rule)), "target": next(iter(rule.values())), "observed": None, "status": "incomplete", "passed": None} for metric, requirements in protocol["decision"]["candidate_gates"].items() for requirement, rule in requirements.items()]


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
        handle.write("# Pre-registered BoundaryVAR-Adapt study\n\n")
        if report.get("partial"):
            handle.write("**PARTIAL VALIDATION REPORT. PERFORMANCE CONTRASTS WITHHELD. Execution or the strict audit is incomplete; no test evaluation was performed.**\n\n")
        else:
            handle.write("**VALIDATION ONLY. Six fresh current-code runs; raw uncalibrated probabilities; no test evaluation. Passing unlocks final-protocol review only.**\n\n")
        handle.write(f"Decision: **{report['decision']['status']}**. {report['decision']['reason']}.\n\n")
        audit = report["scientific_audit"]
        if report.get("partial"):
            handle.write("## Partial report\n\nPerformance contrasts are withheld because the strict audit or execution is incomplete.\n\n")
            for reason in audit.get("failures", []):
                handle.write(f"- {reason}\n")
            if report.get("compute") is not None:
                handle.write("\n## Recorded compute\n\n```json\n" + json.dumps(report["compute"], indent=2) + "\n```\n")
        else:
            handle.write("## Controlled audit\n\n")
            handle.write(f"All six runs share revision `{audit['code_revision']}`, immutable config `{audit['source_config_sha256']}`, caches, data audits, environments, and static prediction identities. Initial heads, action order, accumulation boundaries, and head-dropout streams match within every seed pair. All runs completed 1,144 optimizer steps with no skipped steps.\n\n")
            _markdown_table(handle, ["cohort", "support"], [{"cohort": name, "support": json.dumps(values)} for name, values in audit["supports"].items()])
            for checkpoint, title in (("selected", "Selected checkpoints"), ("final", "Final-epoch sensitivity")):
                handle.write(f"## {title}\n\n")
                if checkpoint == "final":
                    handle.write("Sensitivity only. These outcomes cannot change the decision or replace selected checkpoints.\n\n")
                rows = []
                for metric, values in report[checkpoint]["aggregates"].items():
                    interval = report[checkpoint]["bootstrap"]["results"].get(metric)
                    rows.append({"metric": metric, "frozen_mean": values["frozen_mean"], "adapted_mean": values["adapted_mean"], "delta_mean": values["delta_mean"], "lower_95": interval.get("lower_95") if interval else None, "upper_95": interval.get("upper_95") if interval else None, "valid": interval.get("valid_resamples") if interval else None})
                _markdown_table(handle, ["metric", "frozen_mean", "adapted_mean", "delta_mean", "lower_95", "upper_95", "valid"], rows)
            handle.write("Per-seed values are in the paired CSV files. Per-run outcomes, class supports, confusion matrices, ten-bin calibration details, Between probabilities, training curves, compute, and view-count strata are in `adaptation_report.json`.\n\n")
        handle.write("## Candidate gates\n\n")
        for gate in report["decision"]["candidate_gates"]:
            handle.write(f"- `{gate['metric']}` / `{gate['requirement']}`: **{gate['status'].upper()}**; observed `{_display(gate['observed'])}`; requirement `{gate['operator']} {gate['target']}`.\n")
        handle.write("\nFinal-epoch outcomes never affect these gates.\n")


def _write_artifact_manifest(output_dir: Path, protocol: dict[str, Any], study_manifest: str | Path, report: dict[str, Any]) -> Path:
    inputs = {
        "source_config": {"path": protocol["config_path"], "sha256": sha256_file(protocol["config_path"])},
        "study_manifest": {"path": str(Path(study_manifest).expanduser().resolve()), "sha256": sha256_file(study_manifest)} if Path(study_manifest).expanduser().is_file() else {"path": str(Path(study_manifest).expanduser().resolve()), "sha256": None},
    }
    if not report.get("partial"):
        inputs["run_artifacts"] = {key: value["artifacts"] for key, value in report["runs"].items()}
    path = output_dir / "artifact_manifest.json"
    write_json_atomic(path, {"format_version": 1, "files": {name: sha256_file(output_dir / name) for name in ARTIFACT_NAMES}, "inputs": inputs})
    return path


def _raw_compute_summary(manifest_path: str | Path) -> dict[str, Any] | None:
    path = Path(manifest_path).expanduser().resolve()
    try:
        with path.open(encoding="utf-8") as handle:
            study = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(study, dict):
        return None
    return {
        "study_id": study.get("study_id"),
        "status": study.get("status"),
        "started_at": study.get("started_at"),
        "completed_at": study.get("completed_at"),
        "actual_total_t4_hours": study.get("actual_total_t4_hours"),
        "hard_total_t4_hours": study.get("hard_total_t4_hours"),
        "runs": [{"arm": entry.get("arm"), "seed": entry.get("seed"), "status": entry.get("status"), "started_at": entry.get("started_at"), "completed_at": entry.get("completed_at"), "error": entry.get("error"), "peak_cuda_memory_bytes": entry.get("peak_cuda_memory_bytes")} for entry in study.get("runs", []) if isinstance(entry, dict)],
    }


def _failure_report(protocol: dict[str, Any], manifest_path: str | Path, error: Exception) -> dict[str, Any]:
    compute = _raw_compute_summary(manifest_path)
    compute_inconclusive = bool(compute and (compute.get("status") == "INCONCLUSIVE_COMPUTE" or any(entry.get("status") in {"INCONCLUSIVE_COMPUTE", "not_run_compute_cap"} for entry in compute["runs"])))
    status = "INCONCLUSIVE_COMPUTE" if compute_inconclusive else "inconclusive"
    return {
        "format_version": 1,
        "experiment": protocol["experiment"],
        "partial": True,
        "performance_contrasts_present": False,
        "scope": {"label": "VALIDATION ONLY", "test_evaluated": False, "test_unlocked": False, "historical_runs": "Excluded from all contrasts, gates, and bootstrap"},
        "study_manifest": str(Path(manifest_path).expanduser().resolve()),
        "compute": compute,
        "scientific_audit": {"status": "incomplete" if compute_inconclusive else "failed", "failures": [f"{type(error).__name__}: {error}"]},
        "decision": {"status": status, "reason": "Compute cap, OOM, or incomplete pair" if compute_inconclusive else "Audit/artifact/bootstrap failure takes precedence", "candidate_gates": _incomplete_gates(protocol), "all_candidate_gates_passed": False, "gated_intervals_complete": False, "test_evaluated": False, "test_unlocked": False, "final_epoch_sensitivity_affects_decision": False},
        "bootstrap_settings": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "required_valid_resamples_for_gated_intervals": BOOTSTRAP_RESAMPLES},
    }


def _write_outputs(output_dir: Path, protocol: dict[str, Any], study_manifest: str | Path, report: dict[str, Any]) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paired = report.get("selected", {}).get("paired", [])
    final_paired = report.get("final", {}).get("paired", [])
    bootstrap = [{"metric": metric, "bootstrap_seed": BOOTSTRAP_SEED, "gated_interval": any(gate["metric"] == metric and gate["requirement"] in {"delta_ci95_lower", "delta_ci95_upper"} for gate in report["decision"]["candidate_gates"]), **values} for metric, values in report.get("selected", {}).get("bootstrap", {}).get("results", {}).items()]
    final_bootstrap = [{"metric": metric, "bootstrap_seed": BOOTSTRAP_SEED, "gated_interval": False, **values} for metric, values in report.get("final", {}).get("bootstrap", {}).get("results", {}).items()]
    paths = [output_dir / name for name in ARTIFACT_NAMES]
    write_json_atomic(paths[0], report)
    _write_markdown(paths[1], report)
    _write_csv(paths[2], PAIRED_COLUMNS, paired)
    _write_csv(paths[3], BOOTSTRAP_COLUMNS, bootstrap)
    _write_csv(paths[4], PAIRED_COLUMNS, final_paired)
    _write_csv(paths[5], BOOTSTRAP_COLUMNS, final_bootstrap)
    manifest = _write_artifact_manifest(output_dir, protocol, study_manifest, report)
    return [*paths, manifest]


def write_adaptation_comparison(
    study_manifest: str | Path,
    config_path: str | Path = "configs/experiments/boundaryvar-adapt.yaml",
    output_dir: str | Path | None = None,
) -> list[Path]:
    protocol = load_adaptation_config(config_path)
    _validate_reporting_protocol(protocol)
    destination = Path(output_dir or protocol["reporting"]["output_prefix"]).expanduser().resolve()
    try:
        study, cache = _load_study(study_manifest, protocol)
        audit = _audit_study(study, cache, protocol)
        selected_paired, selected_aggregates, selected_arms = _paired_results(study, "selected")
        draws = _bootstrap_draws(
            sorted({row["match_id"] for row in study["runs"][("frozen", 42)]["predictions"]["selected"]["rows"] if row["cohort"] == "clean"}),
            sorted({row["match_id"] for row in study["runs"][("frozen", 42)]["predictions"]["selected"]["rows"] if row["cohort"] == "severity_2" and row["candidate_nll"] is not None}),
            BOOTSTRAP_RESAMPLES,
            BOOTSTRAP_SEED,
        )
        selected_bootstrap = _match_cluster_bootstrap(study, "selected", selected_paired, BOOTSTRAP_RESAMPLES, draws)
        gates, intervals_complete = _gate_results(protocol, study, selected_aggregates, selected_bootstrap)
        decision = _decision(protocol, gates, intervals_complete)
        final_paired, final_aggregates, final_arms = _paired_results(study, "final")
        final_bootstrap = _match_cluster_bootstrap(study, "final", final_paired, BOOTSTRAP_RESAMPLES, draws)
        report = {
            "format_version": 1,
            "experiment": protocol["experiment"],
            "partial": False,
            "performance_contrasts_present": True,
            "scope": {"label": "VALIDATION ONLY", "test_evaluated": False, "test_unlocked": False, "probabilities": "Saved raw validation probabilities; selected CSV rows match selected-epoch NPY probabilities within 1e-12", "historical_runs": "Excluded from all contrasts, gates, and bootstrap", "primary_delta": "adapted minus frozen within each seed, then equal mean over seeds 42, 43, 44"},
            "study": {key: value for key, value in study.items() if key != "runs"},
            "scientific_audit": audit,
            "runs": {f"{arm}/seed-{seed}": _public_run(run) for (arm, seed), run in sorted(study["runs"].items())},
            "selected": {"checkpoint": "best.safetensors", "paired": selected_paired, "aggregates": selected_aggregates, "arm_seed_aggregates": selected_arms, "bootstrap": selected_bootstrap},
            "final": {"checkpoint": "final.safetensors", "sensitivity_only": True, "affects_decision": False, "paired": final_paired, "aggregates": final_aggregates, "arm_seed_aggregates": final_arms, "bootstrap": final_bootstrap},
            "decision": decision,
            "bootstrap_settings": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "required_valid_resamples_for_gated_intervals": BOOTSTRAP_RESAMPLES, "shared_draws": "Selected and final analyses use the same independent clean/severity-2 draw sequences"},
        }
    except Exception as error:
        report = _failure_report(protocol, study_manifest, error)
    return _write_outputs(destination, protocol, study_manifest, report)

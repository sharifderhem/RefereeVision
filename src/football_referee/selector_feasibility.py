from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .objectives import JOINT_LABELS
from .runtime import new_run_id


PROTOCOL_CANONICAL_SHA256 = "108852278446078de31cb476946ffb7b6722d12f04c118e2ff9b4686d66e3d82"
BINARY_LABELS = ["No Offence", "Offence"]
SANCTION_LABELS = ["No Card", "Yellow", "Red"]
RUN_FILENAMES = (
    "history.json",
    "run.json",
    "resolved_config.yaml",
    "source.json",
    "split_summary.json",
    "training_provenance.json",
    "best_metrics.json",
)
UNAVAILABLE_METRICS = (
    "severity_2_binary_offence_error",
    "clean_joint_multiclass_brier",
    "clean_joint_ece",
    "clean_joint_mce",
    "severity_4_binary_offence_error",
    "overall_supervised_out_of_set_probability_mass",
    "overall_supervised_binary_offence_error",
    "overall_supervised_joint_out_of_set_error",
)
ADDITIONAL_METRICS = (
    "clean_joint_nll",
    "clean_joint_multiclass_brier",
    "clean_joint_ece",
    "clean_joint_mce",
    "clean_conditional_no_card_recall",
    "clean_conditional_yellow_recall",
    "clean_conditional_red_recall",
    "clean_conditional_balanced_accuracy",
    "clean_conditional_macro_f1",
    "severity_2_out_of_set_probability_mass",
    "severity_2_binary_offence_error",
    "severity_4_joint_candidate_nll",
    "severity_4_out_of_set_probability_mass",
    "severity_4_binary_offence_error",
    "severity_4_joint_out_of_set_error",
    "overall_supervised_support",
    "overall_supervised_joint_candidate_nll",
    "overall_supervised_out_of_set_probability_mass",
    "overall_supervised_binary_offence_error",
    "overall_supervised_joint_out_of_set_error",
)
DETERMINISTIC_ARTIFACTS = (
    "selector_feasibility.json",
    "report.md",
    "epochs.csv",
    "per_run.csv",
    "confusion_matrices.csv",
    "additional_metrics.csv",
    "replay_source.json",
)


class AuditFailure(ValueError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AuditFailure(message)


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


def _nested(record: Any, *keys: str) -> Any:
    value = record
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON number is forbidden: {value}")


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required JSON record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle, parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise AuditFailure(f"Unreadable JSON record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required YAML record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise AuditFailure(f"Unreadable YAML record {path}: {error}") from error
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
        writer.writerows({column: "NA" if row.get(column) is None else row.get(column) for column in columns} for row in rows)


def _finite_number(value: Any, name: str) -> float:
    _check(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)),
        f"Required metric {name} is missing, null, non-numeric, or non-finite",
    )
    return float(value)


def _integer(value: Any, name: str) -> int:
    _check(isinstance(value, int) and not isinstance(value, bool), f"{name} must be an integer")
    return value


def load_selector_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    canonical_sha256 = hashlib.sha256(canonical).hexdigest()
    _check(
        canonical_sha256 == PROTOCOL_CANONICAL_SHA256,
        "The immutable selector-feasibility protocol differs from the pre-registered configuration",
    )
    _check(config["experiment"]["id"] == "boundaryvar-selector-feasibility", "Unexpected experiment ID")
    _check(config["experiment"]["status"] == "pre_registered", "The selector protocol must remain pre-registered")
    _check(config["audit"]["seeds"] == [42, 43, 44], "The frozen seeds changed")
    _check(config["audit"]["epochs_per_run"] == 30, "The frozen epoch budget changed")
    _check(len(config["inputs"]["runs"]) == 3, "Exactly three explicit runs are required")
    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_protocol_sha256"] = canonical_sha256
    config["inputs"]["study_manifest"] = str(
        (config_path.parent / config["inputs"]["study_manifest"]).resolve()
    )
    for run in config["inputs"]["runs"]:
        run["run_dir"] = str((config_path.parent / run["run_dir"]).resolve())
    config["reporting"]["output_root"] = str(
        (config_path.parent / config["reporting"]["output_root"]).resolve()
    )
    return config


def _unavailable_metric_records(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    amendment = config["schema_amendment"]
    removed = amendment["removed_eligibility_field"]
    fields = (removed, *amendment["unavailable_descriptive_fields"])
    _check(fields == UNAVAILABLE_METRICS, "The amended unavailable-field registry differs from the replay schema")
    records = {}
    for metric in fields:
        reason = amendment["removal_reason"] if metric == removed else config["reporting"]["additional_descriptive_metrics_unavailable"]
        records[metric] = {
            "value": None,
            "display": "NA",
            "measured": False,
            "imputed": False,
            "reason": reason,
            "schema_field": "schema_amendment.removed_eligibility_field" if metric == removed else "schema_amendment.unavailable_descriptive_fields",
        }
    return records


def classification_from_matrix(
    matrix: Any,
    labels: list[str],
    declared: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    _check(isinstance(matrix, list) and len(matrix) == len(labels), f"{name}: invalid confusion-matrix shape")
    counts: list[list[int]] = []
    for row in matrix:
        _check(isinstance(row, list) and len(row) == len(labels), f"{name}: invalid confusion-matrix shape")
        counts.append([_integer(value, f"{name} confusion-matrix count") for value in row])
    array = np.asarray(counts, dtype=np.int64)
    _check((array >= 0).all(), f"{name}: negative confusion-matrix count")
    recalls: dict[str, float | None] = {}
    f1_values: dict[str, float | None] = {}
    supports: dict[str, int] = {}
    for index, label in enumerate(labels):
        support = int(array[index].sum())
        predicted_support = int(array[:, index].sum())
        true_positive = int(array[index, index])
        recalls[label] = float(true_positive / support) if support else None
        denominator = support + predicted_support
        f1_values[label] = float(2 * true_positive / denominator) if denominator else None
        supports[label] = support
    defined_recalls = [value for value in recalls.values() if value is not None]
    defined_f1 = [value for value in f1_values.values() if value is not None]
    observed = {
        "labels": list(labels),
        "support": int(array.sum()),
        "class_support": supports,
        "accuracy": float(np.trace(array) / array.sum()) if array.sum() else None,
        "balanced_accuracy": float(np.mean(defined_recalls)) if defined_recalls else None,
        "macro_f1": float(np.mean(defined_f1)) if defined_f1 else None,
        "per_class_recall": recalls,
        "per_class_f1": f1_values,
        "confusion_matrix": counts,
    }
    _check(declared.get("labels") == labels, f"{name}: declared label order differs")
    _check(declared.get("support") == observed["support"], f"{name}: declared support differs")
    _check(declared.get("class_support") == supports, f"{name}: declared class support differs")
    for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
        recorded = _finite_number(declared.get(metric), f"{name}.{metric}")
        expected = observed[metric]
        _check(expected is not None and recorded == expected, f"{name}: declared {metric} differs from recomputation")
    for group in ("per_class_recall", "per_class_f1"):
        recorded_group = declared.get(group)
        _check(isinstance(recorded_group, dict), f"{name}: missing {group}")
        for label in labels:
            recorded = _finite_number(recorded_group.get(label), f"{name}.{group}.{label}")
            expected = observed[group][label]
            _check(expected is not None and recorded == expected, f"{name}: declared {group}.{label} differs")
    return observed


def _candidate_descriptive_metrics(
    group: dict[str, Any],
    prefix: str,
    *,
    include_decision_metrics: bool,
) -> dict[str, float]:
    values = {
        f"{prefix}_joint_candidate_nll": _finite_number(
            group.get("joint_candidate_nll"), f"{prefix}.joint_candidate_nll"
        )
    }
    if include_decision_metrics:
        values.update({
            f"{prefix}_out_of_set_probability_mass": _finite_number(
                group.get("out_of_set_probability_mass"), f"{prefix}.out_of_set_probability_mass"
            ),
            f"{prefix}_joint_out_of_set_error": _finite_number(
                group.get("out_of_set_error"), f"{prefix}.out_of_set_error"
            ),
        })
    return values


def audit_epoch_metrics(validation: dict[str, Any], expected_support: dict[str, Any], name: str) -> dict[str, Any]:
    _check(isinstance(validation, dict), f"{name}: validation metrics must be a mapping")
    clean = validation.get("clean")
    _check(isinstance(clean, dict), f"{name}: missing clean metrics")
    binary_record = clean.get("binary_offence")
    joint_record = clean.get("joint")
    conditional_record = clean.get("conditional_sanction")
    for label, record in (
        ("binary", binary_record),
        ("joint", joint_record),
        ("conditional_sanction", conditional_record),
    ):
        _check(isinstance(record, dict), f"{name}: missing clean {label} metrics")
    binary = classification_from_matrix(
        binary_record.get("confusion_matrix"), BINARY_LABELS, binary_record, f"{name} clean binary"
    )
    joint = classification_from_matrix(
        joint_record.get("confusion_matrix"), JOINT_LABELS, joint_record, f"{name} clean joint"
    )
    conditional = classification_from_matrix(
        conditional_record.get("confusion_matrix"),
        SANCTION_LABELS,
        conditional_record,
        f"{name} conditional sanction",
    )
    _check(clean.get("support") == expected_support["clean_actions"], f"{name}: clean support differs")
    _check(binary["support"] == joint["support"] == expected_support["clean_actions"], f"{name}: clean matrix support differs")
    _check(
        joint["class_support"]["No Offence"] == binary["class_support"]["No Offence"] == expected_support["clean_no_offence_actions"],
        f"{name}: clean No Offence support differs",
    )
    _check(
        sum(joint["class_support"][label] for label in JOINT_LABELS[1:])
        == binary["class_support"]["Offence"]
        == conditional["support"]
        == expected_support["clean_offence_actions"],
        f"{name}: clean offence support differs",
    )
    _check(
        conditional["class_support"] == {label: joint["class_support"][joint_label] for label, joint_label in zip(SANCTION_LABELS, JOINT_LABELS[1:], strict=True)},
        f"{name}: conditional sanction and joint offence supports differ",
    )
    primary = validation.get("primary_severity_2")
    severity_4 = validation.get("severity_4")
    overall = validation.get("overall_supervised")
    for label, group in (("severity-2", primary), ("severity-4", severity_4), ("overall", overall)):
        _check(isinstance(group, dict), f"{name}: missing {label} metrics")
    _check(primary.get("support") == expected_support["severity_2_actions"], f"{name}: severity-2 support differs")
    top_nll = _finite_number(validation.get("validation_severity_2_joint_candidate_nll"), f"{name} top-level severity-2 NLL")
    primary_nll = _finite_number(primary.get("joint_candidate_nll"), f"{name} primary severity-2 NLL")
    selection_nll = _finite_number(_nested(validation, "selection", "value"), f"{name} selection NLL")
    _check(top_nll == primary_nll == selection_nll, f"{name}: severity-2 NLL duplicates differ")
    _check(
        _nested(validation, "selection", "metric") == "validation_severity_2_joint_candidate_nll"
        and _nested(validation, "selection", "direction") == "minimize"
        and _nested(validation, "selection", "calibrated") is False,
        f"{name}: invalid selection record",
    )
    values: dict[str, float | int | None] = {
        "clean_support": clean["support"],
        "clean_binary_support": binary["support"],
        "clean_joint_support": joint["support"],
        "clean_conditional_support": conditional["support"],
        "severity_2_support": primary["support"],
        "severity_4_support": severity_4["support"],
        "overall_supervised_support": overall["support"],
        "clean_binary_accuracy": binary["accuracy"],
        "clean_binary_no_offence_recall": binary["per_class_recall"]["No Offence"],
        "clean_binary_offence_recall": binary["per_class_recall"]["Offence"],
        "clean_binary_no_offence_f1": binary["per_class_f1"]["No Offence"],
        "clean_binary_offence_f1": binary["per_class_f1"]["Offence"],
        "clean_binary_balanced_accuracy": binary["balanced_accuracy"],
        "clean_binary_macro_f1": binary["macro_f1"],
        "clean_joint_accuracy": joint["accuracy"],
        "clean_joint_no_offence_recall": joint["per_class_recall"]["No Offence"],
        "clean_joint_offence_no_card_recall": joint["per_class_recall"]["Offence - No Card"],
        "clean_joint_offence_yellow_recall": joint["per_class_recall"]["Offence - Yellow"],
        "clean_joint_offence_red_recall": joint["per_class_recall"]["Offence - Red"],
        "clean_joint_no_offence_f1": joint["per_class_f1"]["No Offence"],
        "clean_joint_offence_no_card_f1": joint["per_class_f1"]["Offence - No Card"],
        "clean_joint_offence_yellow_f1": joint["per_class_f1"]["Offence - Yellow"],
        "clean_joint_offence_red_f1": joint["per_class_f1"]["Offence - Red"],
        "clean_joint_balanced_accuracy": joint["balanced_accuracy"],
        "clean_joint_macro_f1": joint["macro_f1"],
        "clean_joint_nll": _finite_number(joint_record.get("joint_candidate_nll"), f"{name} clean joint NLL"),
        "clean_conditional_accuracy": conditional["accuracy"],
        "clean_conditional_no_card_recall": conditional["per_class_recall"]["No Card"],
        "clean_conditional_yellow_recall": conditional["per_class_recall"]["Yellow"],
        "clean_conditional_red_recall": conditional["per_class_recall"]["Red"],
        "clean_conditional_no_card_f1": conditional["per_class_f1"]["No Card"],
        "clean_conditional_yellow_f1": conditional["per_class_f1"]["Yellow"],
        "clean_conditional_red_f1": conditional["per_class_f1"]["Red"],
        "clean_conditional_balanced_accuracy": conditional["balanced_accuracy"],
        "clean_conditional_macro_f1": conditional["macro_f1"],
        "severity_2_joint_candidate_nll": primary_nll,
        "severity_2_out_of_set_probability_mass": _finite_number(primary.get("out_of_set_probability_mass"), f"{name} severity-2 out-of-set mass"),
        "severity_2_joint_out_of_set_error": _finite_number(primary.get("out_of_set_error"), f"{name} severity-2 joint out-of-set error"),
    }
    try:
        values.update(_candidate_descriptive_metrics(severity_4, "severity_4", include_decision_metrics=True))
        values.update(_candidate_descriptive_metrics(overall, "overall_supervised", include_decision_metrics=False))
    except AuditFailure as error:
        raise AuditFailure(f"{name}: {error}") from error
    _check(values["severity_2_joint_candidate_nll"] == top_nll, f"{name}: internal NLL extraction mismatch")
    if values["clean_binary_no_offence_recall"] > 0.0:
        _check(values["clean_joint_no_offence_recall"] > 0.0, f"{name}: coherent binary/joint No Offence consistency failed")
    for key, value in values.items():
        _finite_number(value, f"{name} {key}")
    values.update({metric: None for metric in UNAVAILABLE_METRICS})
    return {"values": values, "matrices": {"clean_binary": binary, "clean_joint": joint, "conditional_sanction": conditional}}


def audit_history(config: dict[str, Any], history: dict[str, Any], seed: int, run_id: str) -> list[dict[str, Any]]:
    _check(history.get("method") == config["audit"]["method"] and history.get("seed") == seed, f"seed={seed}: history identity mismatch")
    epochs = history.get("epochs")
    count = config["audit"]["epochs_per_run"]
    _check(isinstance(epochs, list) and len(epochs) == count, f"seed={seed}: history must contain exactly {count} epochs")
    _check([epoch.get("epoch") for epoch in epochs if isinstance(epoch, dict)] == list(range(1, count + 1)), f"seed={seed}: epochs must be contiguous 1 through {count}")
    audited = []
    for epoch in epochs:
        number = epoch["epoch"]
        audited_epoch = audit_epoch_metrics(
            epoch.get("validation"), config["audit"]["expected_validation_support"], f"seed={seed} epoch={number}"
        )
        audited.append({"seed": seed, "run_id": run_id, "epoch": number, **audited_epoch})
    return audited


def _compare(value: float, operator: str, target: float) -> bool:
    if operator == "gt":
        return value > target
    if operator == "gte":
        return value >= target
    if operator == "lte":
        return value <= target
    if operator == "eq":
        return value == target
    raise AuditFailure(f"Unsupported selector operator: {operator}")


def predicate_results(config: dict[str, Any], epoch: dict[str, Any], incumbent: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    allowance = config["selector"]["severity_2_nll_absolute_regression_budget"]
    for metric, rule in config["selector"]["eligibility"].items():
        value = epoch["values"][metric]
        if "gt" in rule:
            operator, target = "gt", float(rule["gt"])
        elif "eq" in rule:
            operator, target = "eq", float(rule["eq"])
        elif "relative_to_incumbent" in rule:
            operator, target = rule["relative_to_incumbent"], incumbent["values"][metric]
        elif "relative_to_incumbent_with_absolute_allowance" in rule:
            operator = rule["relative_to_incumbent_with_absolute_allowance"]
            target = incumbent["values"][metric] + allowance
        else:
            raise AuditFailure(f"Unsupported frozen predicate for {metric}: {rule}")
        passed = _compare(value, operator, target)
        results.append({
            "metric": metric,
            "operator": operator,
            "target": target,
            "observed": value,
            "delta_from_incumbent": value - incumbent["values"][metric],
            "passed": passed,
        })
    return results


def select_run_epochs(config: dict[str, Any], epochs: list[dict[str, Any]]) -> dict[str, Any]:
    count = config["audit"]["epochs_per_run"]
    _check(len(epochs) == count, f"Selection requires exactly {count} audited epochs")
    _check([epoch["epoch"] for epoch in epochs] == list(range(1, count + 1)), "Selection requires contiguous ordered epochs")
    nll_metric = "severity_2_joint_candidate_nll"
    incumbent = min(epochs, key=lambda epoch: epoch["values"][nll_metric])
    for epoch in epochs:
        predicates = predicate_results(config, epoch, incumbent)
        epoch["predicates"] = predicates
        epoch["failure_reasons"] = [predicate["metric"] for predicate in predicates if not predicate["passed"]]
        epoch["eligible"] = all(predicate["passed"] for predicate in predicates)
        epoch["is_incumbent"] = epoch["epoch"] == incumbent["epoch"]
        epoch["selected"] = False
        epoch["selected_recheck_passed"] = None
    eligible = [epoch for epoch in epochs if epoch["eligible"]]
    selected = None
    recheck_passed = None
    if eligible:
        selected = min(
            eligible,
            key=lambda epoch: (
                epoch["values"][nll_metric],
                -epoch["values"]["clean_binary_balanced_accuracy"],
                epoch["epoch"],
            ),
        )
        recheck = predicate_results(config, selected, incumbent)
        recheck_passed = all(predicate["passed"] for predicate in recheck)
        recheck_passed = recheck_passed and recheck == selected["predicates"]
        selected["selected"] = True
        selected["selected_recheck_passed"] = recheck_passed
    return {
        "seed": epochs[0]["seed"],
        "run_id": epochs[0]["run_id"],
        "status": "SELECTED" if selected is not None and recheck_passed else "RECHECK_FAILED" if selected is not None else "NO_ELIGIBLE",
        "incumbent_epoch": incumbent["epoch"],
        "selected_epoch": selected["epoch"] if selected is not None else None,
        "eligible_epochs": [epoch["epoch"] for epoch in eligible],
        "eligible_count": len(eligible),
        "selected_recheck_passed": recheck_passed,
        "incumbent": incumbent,
        "selected": selected,
        "epochs": epochs,
        "second_selection_attempted": False,
        "fallback_used": False,
    }


def feasibility_decision(run_results: list[dict[str, Any]]) -> dict[str, Any]:
    complete_seeds = len(run_results) == 3 and sorted(run["seed"] for run in run_results) == [42, 43, 44]
    failure_kind = None
    if not complete_seeds:
        status = "INVALID"
        failure_kind = "incomplete_seed_results"
        reason = "Exactly one valid result for each frozen seed is required; no missing-seed aggregate or conclusion is permitted"
    elif any(run["status"] == "RECHECK_FAILED" for run in run_results):
        status = "INVALID"
        failure_kind = "selected_recheck_implementation"
        reason = "A selected-epoch recheck failed; this is an implementation failure and no second selection is permitted"
    elif any(run["status"] == "NO_ELIGIBLE" for run in run_results):
        status = "STOP"
        reason = "At least one valid seed has no eligible epoch; the numerical selector family fails without retraining"
    else:
        status = "GO"
        reason = "All valid seeds have eligible epochs and successful selected rechecks; prospective design only"
    return {
        "status": status,
        "failure_kind": failure_kind,
        "reason": reason,
        "performance_conclusion": status != "INVALID",
        "prospective_design_only": status == "GO",
        "test_evaluated": False,
        "test_unlocked": False,
        "checkpoint_promoted": False,
        "uncertainty_estimated": False,
        "bootstrap_performed": False,
    }


def _controlled_config(resolved: dict[str, Any]) -> dict[str, Any]:
    controlled = deepcopy(resolved)
    controlled.pop("config_path", None)
    controlled["training"]["seed"] = None
    controlled["training"]["output_dir"] = None
    return controlled


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    manifest_path = Path(config["inputs"]["study_manifest"])
    _check(manifest_path.is_file(), f"Study manifest does not exist: {manifest_path}")
    observed = _sha256(manifest_path)
    _check(observed == config["inputs"]["study_manifest_sha256"], "Study manifest SHA256 differs from frozen input")
    hashes = {"study_manifest": {"path": str(manifest_path), "sha256": observed}}
    run_paths = []
    for expected in config["inputs"]["runs"]:
        run_path = Path(expected["run_dir"])
        _check(run_path.is_dir() and run_path.name == expected["run_id"], f"seed={expected['seed']}: invalid explicit run directory")
        _check(set(expected["sha256"]) == set(RUN_FILENAMES), f"seed={expected['seed']}: frozen file hash registry is incomplete")
        run_hashes = {}
        for filename in RUN_FILENAMES:
            path = run_path / filename
            _check(path.is_file(), f"seed={expected['seed']}: required input is missing: {filename}")
            digest = _sha256(path)
            _check(digest == expected["sha256"][filename], f"seed={expected['seed']}: SHA256 mismatch for {filename}")
            run_hashes[filename] = digest
        hashes[expected["run_id"]] = {"path": str(run_path), "sha256": run_hashes}
        run_paths.append(run_path)
    return hashes


def _load_audited_runs(config: dict[str, Any], input_hashes: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = Path(config["inputs"]["study_manifest"])
    study = _read_json(manifest_path)
    _check(study.get("status") == "completed" and bool(study.get("completed_at")), "Source study is not completed")
    _check(study.get("test_evaluated") is False, "Source study must explicitly record test_evaluated=false")
    _check(study.get("smoke") is False and study.get("pipeline_validation_only") is False, "Smoke source study is refused")
    _check(_nested(study, "source", "code_revision") == config["audit"]["code_revision"], "Study revision differs from frozen revision")
    _check(_nested(study, "config", "sha256") == config["audit"]["pooling_config_sha256"], "Study config hash differs from frozen hash")
    entries = study.get("runs")
    _check(isinstance(entries, list), "Study manifest has no explicit run list")
    selected_entries = [
        entry for entry in entries
        if isinstance(entry, dict) and entry.get("method") == "candidate" and entry.get("pooling") == "max"
    ]
    _check(len(selected_entries) == 3, "Study must contain exactly three candidate/max runs")
    _check(len({entry.get("run_id") for entry in selected_entries}) == 3, "Duplicate candidate/max run IDs")
    by_seed = {entry.get("seed"): entry for entry in selected_entries}
    _check(set(by_seed) == set(config["audit"]["seeds"]), "Candidate/max manifest seeds differ from frozen seeds")
    loaded = []
    for expected in config["inputs"]["runs"]:
        seed = expected["seed"]
        run_id = expected["run_id"]
        label = f"seed={seed}"
        entry = by_seed[seed]
        run_path = Path(expected["run_dir"])
        _check(entry.get("run_id") == run_id, f"{label}: run ID differs between config and manifest")
        manifest_run_dir = entry.get("run_dir")
        _check(isinstance(manifest_run_dir, str) and bool(manifest_run_dir), f"{label}: manifest run directory is missing")
        manifest_parts = Path(manifest_run_dir).expanduser().parts
        _check(len(manifest_parts) >= 3 and manifest_parts[-3:] == run_path.parts[-3:], f"{label}: candidate/seed/run-ID path identity differs between config and manifest")
        _check(entry.get("status") == "completed" and entry.get("error") is None and bool(entry.get("completed_at")), f"{label}: manifest run is incomplete")
        _check(entry.get("smoke") is False and entry.get("pipeline_validation_only") is False, f"{label}: smoke manifest run is refused")
        flags = entry.get("smoke_flags")
        _check(isinstance(flags, dict) and flags.get("explicit_smoke") is False, f"{label}: invalid smoke flags")
        _check(all(flags.get(key) is None for key in ("limit", "epochs_override", "batch_size_override", "learning_rate_override")), f"{label}: scientific override recorded")
        record = _read_json(run_path / "run.json")
        resolved = _read_yaml(run_path / "resolved_config.yaml")
        source = _read_json(run_path / "source.json")
        split = _read_json(run_path / "split_summary.json")
        provenance = _read_json(run_path / "training_provenance.json")
        best = _read_json(run_path / "best_metrics.json")
        history = _read_json(run_path / "history.json")
        _check(record.get("run_id") == run_id, f"{label}: run.json run_id mismatch")
        _check(record.get("experiment") == "boundaryvar-candidate", f"{label}: unexpected source experiment")
        _check(record.get("method") == resolved.get("method") == "candidate", f"{label}: method records disagree")
        _check(record.get("pooling") == _nested(resolved, "model", "pooling") == "max", f"{label}: pooling records disagree")
        _check(record.get("seed") == _nested(resolved, "training", "seed") == seed, f"{label}: seed records disagree")
        _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and not record.get("smoke_reasons"), f"{label}: run.json marks smoke")
        _check(record.get("test_evaluated") is False, f"{label}: test_evaluated must be false")
        _check(_nested(resolved, "training", "smoke") is False and split.get("smoke") is False and split.get("limit") is None, f"{label}: smoke/limited config")
        _check(_nested(resolved, "training", "epochs") == 30 and record.get("final_epoch") == 30, f"{label}: epoch budget differs")
        _check(split.get("train_provenance_complete") is True and split.get("validation_provenance_complete") is True, f"{label}: incomplete cache provenance")
        _check(split.get("calibration_used_for_training_or_selection") is False, f"{label}: calibration used for training/selection")
        _check(split.get("fit_match_overlap_with_calibration") == [] and split.get("training_seed_independent") is True, f"{label}: invalid split provenance")
        _check(record.get("split_summary") == split, f"{label}: split summary differs from run.json")
        validation_support = split.get("validation")
        expected_support = config["audit"]["expected_validation_support"]
        _check(isinstance(validation_support, dict), f"{label}: missing validation support")
        _check(validation_support.get("actions") == expected_support["actions"] and validation_support.get("matches") == expected_support["matches"], f"{label}: validation support differs")
        _check(_nested(validation_support, "cohorts", "clean", "actions") == expected_support["clean_actions"], f"{label}: clean support differs")
        _check(_nested(validation_support, "cohorts", "clean", "matches") == expected_support["matches"], f"{label}: clean match support differs")
        _check(_nested(validation_support, "cohorts", "severity_2", "actions") == expected_support["severity_2_actions"], f"{label}: severity-2 support differs")
        _check(_nested(validation_support, "cohorts", "severity_2", "matches") == expected_support["severity_2_matches"], f"{label}: severity-2 match support differs")
        _check(source.get("source_config") == _nested(record, "source", "source_config"), f"{label}: source config identity differs")
        _check(source.get("code_revision") == _nested(record, "source", "code_revision") == config["audit"]["code_revision"], f"{label}: code revision differs")
        _check(source.get("config_sha256") == _nested(record, "source", "config_sha256") == config["audit"]["pooling_config_sha256"], f"{label}: source config hash differs")
        source_files = source.get("source_files_sha256")
        _check(isinstance(source_files, dict) and source_files and all(_is_sha256(value) for value in source_files.values()), f"{label}: incomplete source file hashes")
        _check(record.get("training_provenance") == provenance == entry.get("training_provenance"), f"{label}: training provenance records differ")
        _check(provenance.get("batch_order_epochs") == 30 and provenance.get("additional_rng_consumption") is False, f"{label}: invalid training provenance")
        _check(provenance.get("batch_size") == _nested(resolved, "training", "batch_size"), f"{label}: batch-size provenance differs")
        _check(_is_sha256(provenance.get("initial_parameter_sha256")) and _is_sha256(provenance.get("batch_order_fingerprint")), f"{label}: missing training fingerprints")
        caches = record.get("caches")
        _check(isinstance(caches, dict), f"{label}: cache records missing")
        _check(entry.get("cache_provenance") == caches, f"{label}: cache provenance differs from manifest")
        for split_name in ("train", "validation"):
            cache = caches.get(split_name)
            _check(isinstance(cache, dict) and cache == source.get(f"{split_name}_cache"), f"{label}: {split_name} cache records differ")
            _check(cache.get("sha256") == _nested(study, "caches", split_name, "sha256"), f"{label}: {split_name} cache differs from study")
            _check(_is_sha256(cache.get("sha256")) and cache.get("complete") is True and cache.get("partial") is False and cache.get("smoke_cache") is False, f"{label}: invalid {split_name} cache")
        _check(record.get("metrics", {}).get("best") == best, f"{label}: embedded best metrics differ")
        _check(_nested(best, "selection", "metric") == "validation_severity_2_joint_candidate_nll" and _nested(best, "selection", "direction") == "minimize" and _nested(best, "selection", "calibrated") is False, f"{label}: incumbent selection rule differs")
        epochs = audit_history(config, history, seed, run_id)
        incumbent = min(epochs, key=lambda epoch: epoch["values"]["severity_2_joint_candidate_nll"])
        _check(record.get("best_epoch") == entry.get("best_epoch") == incumbent["epoch"], f"{label}: incumbent is not the earliest NLL minimum")
        _check(record.get("best_checkpoint") == "best.safetensors" and record.get("best_checkpoint_restored") is True, f"{label}: incumbent checkpoint was not restored")
        best_nll = _finite_number(_nested(best, "primary_severity_2", "joint_candidate_nll"), f"{label} best NLL")
        _check(best_nll == incumbent["values"]["severity_2_joint_candidate_nll"], f"{label}: best_metrics NLL differs from incumbent")
        best_audited = audit_epoch_metrics(best, config["audit"]["expected_validation_support"], f"{label} best_metrics")
        _check(best_audited == {"values": incumbent["values"], "matrices": incumbent["matrices"]}, f"{label}: best_metrics differs from the complete incumbent epoch")
        loaded.append({
            "seed": seed,
            "run_id": run_id,
            "run_dir": str(run_path),
            "manifest_entry": entry,
            "record": record,
            "resolved": resolved,
            "controlled_config": _controlled_config(resolved),
            "source": source,
            "split": split,
            "caches": caches,
            "provenance": provenance,
            "best": best,
            "epochs": epochs,
        })
    reference = loaded[0]
    for run in loaded[1:]:
        label = f"seed={run['seed']}"
        _check(run["controlled_config"] == reference["controlled_config"], f"{label}: controlled config differs")
        _check(run["split"] == reference["split"], f"{label}: split/support provenance differs")
        _check(run["caches"] == reference["caches"], f"{label}: cache provenance differs")
        _check(run["source"].get("source_files_sha256") == reference["source"].get("source_files_sha256"), f"{label}: source file hashes differ")
    study_record = {
        "study_id": study.get("study_id"),
        "path": str(manifest_path),
        "sha256": input_hashes["study_manifest"]["sha256"],
        "code_revision": _nested(study, "source", "code_revision"),
        "config_sha256": _nested(study, "config", "sha256"),
        "selected_runs": 3,
        "test_evaluated": False,
        "smoke": False,
    }
    return {"study": study_record, "input_hashes": input_hashes, "runs": loaded}, loaded


def _replay_source(config: dict[str, Any]) -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent
    paths = [Path(__file__).resolve(), package_dir / "objectives.py", package_dir / "runtime.py", package_dir.parents[1] / "experiments" / "run_selector_feasibility.py"]
    files = {str(path): _sha256(path) for path in paths if path.is_file()}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(config["config_path"]).parent, check=True, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        revision = None
    return {
        "code_revision": revision,
        "source_files_sha256": files,
        "replay_source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
    }


def _epoch_rows(run_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in run_results:
        for epoch in run["epochs"]:
            row = {
                "seed": run["seed"],
                "run_id": run["run_id"],
                "epoch": epoch["epoch"],
                "incumbent_epoch": run["incumbent_epoch"],
                "is_incumbent": epoch["is_incumbent"],
                "eligible": epoch["eligible"],
                "selected": epoch["selected"],
                "selected_recheck_passed": epoch["selected_recheck_passed"],
                "failure_reasons": ";".join(epoch["failure_reasons"]),
                **epoch["values"],
            }
            for predicate in epoch["predicates"]:
                metric = predicate["metric"]
                row[f"predicate_{metric}"] = predicate["passed"]
                row[f"predicate_{metric}_observed"] = predicate["observed"]
                row[f"predicate_{metric}_target"] = predicate["target"]
                row[f"predicate_{metric}_delta"] = predicate["delta_from_incumbent"]
            rows.append(row)
    return rows


def _per_run_rows(run_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in run_results:
        row = {
            "seed": run["seed"],
            "run_id": run["run_id"],
            "status": run["status"],
            "incumbent_epoch": run["incumbent_epoch"],
            "selected_epoch": run["selected_epoch"],
            "eligible_epochs": json.dumps(run["eligible_epochs"], separators=(",", ":")),
            "eligible_count": run["eligible_count"],
            "selected_recheck_passed": run["selected_recheck_passed"],
            "fallback_used": run["fallback_used"],
            "second_selection_attempted": run["second_selection_attempted"],
        }
        metrics = list(run["incumbent"]["values"])
        for metric in metrics:
            incumbent = run["incumbent"]["values"][metric]
            row[f"incumbent_{metric}"] = incumbent
            if run["selected"] is None:
                row[f"selected_{metric}"] = None
                row[f"delta_{metric}"] = None
            else:
                selected = run["selected"]["values"][metric]
                row[f"selected_{metric}"] = selected
                row[f"delta_{metric}"] = selected - incumbent if selected is not None and incumbent is not None else None
        rows.append(row)
    return rows


def _confusion_rows(run_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for run in run_results:
        for epoch in run["epochs"]:
            for kind, matrix in epoch["matrices"].items():
                for actual_index, actual in enumerate(matrix["labels"]):
                    for predicted_index, predicted in enumerate(matrix["labels"]):
                        rows.append({
                            "seed": run["seed"],
                            "run_id": run["run_id"],
                            "epoch": epoch["epoch"],
                            "kind": kind,
                            "actual": actual,
                            "predicted": predicted,
                            "count": matrix["confusion_matrix"][actual_index][predicted_index],
                            "actual_support": matrix["class_support"][actual],
                            "is_incumbent": epoch["is_incumbent"],
                            "selected": epoch["selected"],
                        })
    return rows


def _additional_rows(
    run_results: list[dict[str, Any]],
    unavailable_metrics: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "seed": run["seed"],
            "run_id": run["run_id"],
            "epoch": epoch["epoch"],
            "metric": metric,
            "value": epoch["values"][metric],
            "availability": "NA" if metric in unavailable_metrics else "available",
            "unavailable_reason": unavailable_metrics.get(metric, {}).get("reason"),
            "is_incumbent": epoch["is_incumbent"],
            "selected": epoch["selected"],
        }
        for run in run_results
        for epoch in run["epochs"]
        for metric in ADDITIONAL_METRICS
    ]


def _display(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "PASS" if value else "FAIL"
    if isinstance(value, float):
        return repr(value)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _markdown_table(handle: Any, columns: list[str], rows: list[dict[str, Any]]) -> None:
    handle.write("| " + " | ".join(columns) + " |\n")
    handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(_display(row.get(column)) for column in columns) + " |\n")
    handle.write("\n")


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Frozen BoundaryVAR selector-feasibility screen\n\n")
        handle.write("**Validation-history replay only. No training, inference, test evaluation, checkpoint promotion, uncertainty estimation, or bootstrap.**\n\n")
        amendment = report["schema_amendment"]
        handle.write("## Pre-replay schema amendment\n\n")
        handle.write(f"Amendment `{amendment['id']}` was applied before replay. Original config SHA256: `{amendment['original_config_sha256']}`. Stage: {amendment['stage']}. Basis: {amendment['basis']}.\n\n")
        handle.write(f"The removed eligibility field is `{amendment['removed_eligibility_field']}`: {amendment['removal_reason']}\n\n")
        handle.write("The joint-zero implication is a methodological note only. No severity-2 binary offence error was measured, imputed, or counted as independent evidence.\n\n")
        _markdown_table(handle, ["metric", "value", "reason"], [
            {**record, "metric": metric, "value": "NA"}
            for metric, record in report["unavailable_metrics"].items()
        ])
        handle.write(f"Decision: **{report['decision']['status']}**. {report['decision']['reason']}.\n\n")
        if report["decision"]["status"] == "INVALID":
            failure_kind = report["decision"].get("failure_kind")
            if failure_kind == "selected_recheck_implementation":
                handle.write("The artifact and metric audits passed, but a selected-epoch recheck failed. This is an implementation failure; no second selection was attempted and no selector-performance conclusion is available.\n\n")
            else:
                handle.write("The artifact/metric audit or required-input validation failed; this report makes no selector-performance conclusion.\n\n")
                handle.write("## Audit failures\n\n")
                for failure in report["audit"]["failures"]:
                    handle.write(f"- {_display(failure)}\n")
                handle.write("\n")
        else:
            handle.write("All three explicit candidate/max runs passed the artifact and metric audits. All hard predicates were evaluated before ranking. No fallback or alternative epoch was used.\n\n")
        rows = [{
            "seed": run["seed"],
            "run_id": run["run_id"],
            "status": run["status"],
            "incumbent": run["incumbent_epoch"],
            "selected": run["selected_epoch"],
            "eligible_count": run["eligible_count"],
            "eligible_epochs": json.dumps(run["eligible_epochs"], separators=(",", ":")),
            "recheck": run["selected_recheck_passed"],
        } for run in report.get("runs", [])]
        if rows:
            handle.write("## Per-run selection\n\n")
            _markdown_table(handle, ["seed", "run_id", "status", "incumbent", "selected", "eligible_count", "eligible_epochs", "recheck"], rows)
            selected_rows = []
            for run in report["runs"]:
                for metric in config_metrics(run):
                    selected_rows.append({
                        "seed": run["seed"],
                        "metric": metric,
                        "incumbent": run["incumbent"]["values"][metric],
                        "selected": run["selected"]["values"][metric] if run["selected"] else None,
                        "delta": run["selected"]["values"][metric] - run["incumbent"]["values"][metric] if run["selected"] and run["selected"]["values"][metric] is not None and run["incumbent"]["values"][metric] is not None else None,
                    })
            handle.write("## Frozen selector metrics\n\n")
            _markdown_table(handle, ["seed", "metric", "incumbent", "selected", "delta"], selected_rows)
        handle.write("## Provenance and reproducibility\n\n")
        handle.write(f"Canonical amended protocol SHA256: `{report['provenance']['canonical_protocol_sha256']}`; amended config file SHA256: `{report['provenance']['config_file_sha256']}`; original config SHA256: `{report['provenance']['original_config_sha256']}`.\n\n")
        handle.write(f"Replay source SHA256: `{report['provenance']['replay_source_sha256']}`; code revision: `{report['provenance']['code_revision']}`.\n\n")
        handle.write("The complete 90-row epoch table, all predicate targets/outcomes/failure reasons, per-run deltas, confusion matrices, descriptive metrics, input hashes, and artifact hashes are exported alongside this report. Positive binary/joint No Offence remains a redundant consistency requirement. Zero severity-2 joint out-of-set error implies zero binary offence error only mathematically under coherent joint probabilities; no binary-error value is measured or counted as independent evidence. No seed means or uncertainty estimates are computed.\n")


def config_metrics(run: dict[str, Any]) -> list[str]:
    return list(run["incumbent"]["values"])


def _base_report(config: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "experiment": config["experiment"],
        "schema_amendment": deepcopy(config["schema_amendment"]),
        "unavailable_metrics": _unavailable_metric_records(config),
        "scope": {
            "validation_history_replay_only": True,
            "training_performed": False,
            "inference_performed": False,
            "test_evaluated": False,
            "test_unlocked": False,
            "uncertainty": None,
            "bootstrap_performed": False,
        },
        "provenance": {
            "config_path": config["config_path"],
            "config_file_sha256": config["config_file_sha256"],
            "canonical_protocol_sha256": config["canonical_protocol_sha256"],
            "schema_amendment_id": config["schema_amendment"]["id"],
            "original_config_sha256": config["schema_amendment"]["original_config_sha256"],
            "code_revision": source["code_revision"],
            "replay_source_sha256": source["replay_source_sha256"],
            "environment_artifact": "environment.json",
            "replay_source_artifact": "replay_source.json",
        },
        "deterministic_repeat": {
            "status": "not_run",
            "comparison": "Repeat the committed replay into two fresh directories and byte-compare deterministic artifacts",
            "artifacts": list(DETERMINISTIC_ARTIFACTS),
        },
        "test_evaluated": False,
    }


def _write_outputs(output_dir: Path, report: dict[str, Any], source: dict[str, Any]) -> list[Path]:
    run_results = report.get("runs", [])
    epoch_rows = _epoch_rows(run_results)
    per_run_rows = _per_run_rows(run_results)
    confusion_rows = _confusion_rows(run_results)
    additional_rows = _additional_rows(run_results, report["unavailable_metrics"])
    metric_names = list(run_results[0]["incumbent"]["values"]) if run_results else []
    predicate_names = list(report.get("selector", {}).get("eligibility", {}))
    epoch_columns = ["seed", "run_id", "epoch", "incumbent_epoch", "is_incumbent", "eligible", "selected", "selected_recheck_passed", "failure_reasons", *metric_names]
    for metric in predicate_names:
        epoch_columns.extend((f"predicate_{metric}", f"predicate_{metric}_observed", f"predicate_{metric}_target", f"predicate_{metric}_delta"))
    per_run_columns = ["seed", "run_id", "status", "incumbent_epoch", "selected_epoch", "eligible_epochs", "eligible_count", "selected_recheck_passed", "fallback_used", "second_selection_attempted"]
    for prefix in ("incumbent_", "selected_", "delta_"):
        per_run_columns.extend(f"{prefix}{metric}" for metric in metric_names)
    paths = {
        "json": output_dir / "selector_feasibility.json",
        "markdown": output_dir / "report.md",
        "epochs": output_dir / "epochs.csv",
        "per_run": output_dir / "per_run.csv",
        "confusion": output_dir / "confusion_matrices.csv",
        "additional": output_dir / "additional_metrics.csv",
        "source": output_dir / "replay_source.json",
        "environment": output_dir / "environment.json",
        "provenance": output_dir / "replay_provenance.json",
    }
    _write_csv(paths["epochs"], epoch_columns, epoch_rows)
    _write_csv(paths["per_run"], per_run_columns, per_run_rows)
    _write_csv(paths["confusion"], ["seed", "run_id", "epoch", "kind", "actual", "predicted", "count", "actual_support", "is_incumbent", "selected"], confusion_rows)
    _write_csv(paths["additional"], ["seed", "run_id", "epoch", "metric", "value", "availability", "unavailable_reason", "is_incumbent", "selected"], additional_rows)
    _write_json(paths["source"], source)
    _write_json(paths["environment"], report.pop("_environment"))
    _write_json(paths["provenance"], {
        "created_at": report.pop("_created_at"),
        "output_dir": str(output_dir),
        "config_path": report["provenance"]["config_path"],
        "canonical_protocol_sha256": report["provenance"]["canonical_protocol_sha256"],
        "schema_amendment": deepcopy(report["schema_amendment"]),
        "unavailable_metrics": deepcopy(report["unavailable_metrics"]),
    })
    _write_json(paths["json"], report)
    _write_markdown(paths["markdown"], report)
    manifest_path = output_dir / "artifact_manifest.json"
    files = sorted(path for path in output_dir.iterdir() if path.is_file() and path != manifest_path)
    _write_json(manifest_path, {"format_version": 1, "files": {path.name: _sha256(path) for path in files}})
    return [paths["json"], paths["markdown"], paths["epochs"], paths["per_run"], paths["confusion"], paths["additional"], manifest_path]


def _environment() -> dict[str, Any]:
    packages = {}
    for package in ("numpy", "pyyaml", "scikit-learn", "torch"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "captured_at": _timestamp(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
    }


def run_selector_feasibility(config_path: str | Path = "configs/experiments/boundaryvar-selector-feasibility.yaml") -> list[Path]:
    config = load_selector_config(config_path)
    output_root = Path(config["reporting"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / f"{config['experiment']['id']}-{new_run_id()}"
    output_dir.mkdir(parents=False, exist_ok=False)
    source = _replay_source(config)
    report = _base_report(config, source)
    report["_environment"] = _environment()
    report["_created_at"] = _timestamp()
    report["selector"] = config["selector"]
    input_hashes = {}
    try:
        input_hashes = _preflight_inputs(config)
        replay, loaded = _load_audited_runs(config, input_hashes)
        run_results = [select_run_epochs(config, run["epochs"]) for run in loaded]
        decision = feasibility_decision(run_results)
        report.update({
            "study": replay["study"],
            "input_hashes": replay["input_hashes"],
            "audit": {
                "status": "passed",
                "failures": [],
                "runs": 3,
                "epochs_per_run": 30,
                "epochs": 90,
                "code_revision": config["audit"]["code_revision"],
                "pooling_config_sha256": config["audit"]["pooling_config_sha256"],
                "shared_cache_split_controlled_provenance": True,
                "confusion_matrices_recomputed": True,
                "incumbents_recomputed_earliest_nll_minimum": True,
                "test_evaluated": False,
            },
            "runs": run_results,
            "decision": decision,
        })
    except Exception as error:
        report.update({
            "input_hashes": input_hashes,
            "audit": {"status": "failed", "failures": [f"{type(error).__name__}: {error}"]},
            "runs": [],
            "decision": {
                "status": "INVALID",
                "failure_kind": "artifact_metric_audit",
                "reason": "Artifact or metric audit failed; no selector-performance conclusion is available",
                "performance_conclusion": False,
                "prospective_design_only": False,
                "test_evaluated": False,
                "test_unlocked": False,
                "checkpoint_promoted": False,
                "uncertainty_estimated": False,
                "bootstrap_performed": False,
            },
        })
    return _write_outputs(output_dir, report, source)

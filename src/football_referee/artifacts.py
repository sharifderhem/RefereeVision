from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import yaml

from .contracts import PREDICTION_SCHEMA_VERSION, REVIEW_EXPORT_SCHEMA_VERSION
from .objectives import JOINT_LABELS


PROMOTED_ARTIFACT_SCHEMA_VERSION = "referevision.promoted-artifact/v2"
SUPPORTED_DECODER = "opencv_video_capture"
SERVING_IMPLEMENTATION_VERSION = "boundaryvar-serving/v2"
SERVING_SOURCE_FILES = (
    "artifacts.py",
    "boundary_model.py",
    "contracts.py",
    "features.py",
    "inference.py",
    "inference_support.py",
    "objectives.py",
    "transforms.py",
    "video.py",
    "view_analysis.py",
)
OFFENCE_LABELS = ["No Offence", "Offence"]
SANCTION_LABELS = ["No Card", "Yellow", "Red"]
HISTORICAL_LABELS = ["No Offence", "Offence - No Card", "Offence - Card"]
EVALUATION_LABELS = {
    "joint": JOINT_LABELS,
    "offence": OFFENCE_LABELS,
    "conditional_sanction": SANCTION_LABELS,
    "historical_three_class": HISTORICAL_LABELS,
}
_HASH = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SEMANTIC_VERSION = re.compile(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ArtifactValidationError(ValueError):
    pass


def _fail(path: str, message: str) -> None:
    raise ArtifactValidationError(f"{path}: {message}")


def _mapping(value: Any, path: str, required: set[str], optional: set[str] | None = None) -> dict:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    optional = optional or set()
    missing = required - value.keys()
    unknown = value.keys() - required - optional
    if missing:
        _fail(path, f"missing fields {sorted(missing)}")
    if unknown:
        _fail(path, f"unknown fields {sorted(unknown)}")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(path, "must be a non-empty string")
    return value


def _integer(value: Any, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        _fail(path, f"must be an integer >= {minimum}")
    return value


def _number(value: Any, path: str, minimum: float = 0.0, maximum: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, "must be a number")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= maximum:
        _fail(path, f"must be finite and in [{minimum}, {maximum}]")
    return result


def _boolean(value: Any, path: str, expected: bool | None = None) -> bool:
    if not isinstance(value, bool) or (expected is not None and value is not expected):
        _fail(path, f"must be {expected if expected is not None else 'boolean'}")
    return value


def _hash(value: Any, path: str) -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        _fail(path, "must be a lowercase SHA256 hex digest")
    return value


def _file_evidence(value: Any, path: str) -> None:
    value = _mapping(value, path, {"path", "sha256"})
    portable = _string(value["path"], f"{path}.path")
    if "\\" in portable or any(character in portable for character in "*?[]"):
        _fail(f"{path}.path", "must be an unambiguous POSIX-style relative file path")
    parsed = PurePosixPath(portable)
    if (
        parsed.is_absolute()
        or not parsed.parts
        or any(part in {"", ".", ".."} for part in parsed.parts)
        or any(part.lower() in {"latest", "current"} for part in parsed.parts)
        or portable.endswith("/")
        or ":" in parsed.parts[0]
    ):
        _fail(f"{path}.path", "must be a portable, explicit relative file path without traversal or aliases")
    _hash(value["sha256"], f"{path}.sha256")


def _labels(value: Any, path: str, expected: list[str]) -> None:
    if value != expected:
        _fail(path, f"must exactly equal {expected!r}")


def _timestamp(value: Any, path: str) -> datetime:
    text = _string(value, path)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ArtifactValidationError(f"{path}: must be an ISO 8601 timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        _fail(path, "must include a timezone")
    return parsed


def _metrics(value: Any, path: str, class_support: dict) -> None:
    value = _mapping(
        value,
        path,
        {"accuracy", "balanced_accuracy", "macro_f1", "per_class_recall", "confusion_matrix"},
    )
    for name in ("accuracy", "balanced_accuracy", "macro_f1"):
        _number(value[name], f"{path}.{name}")
    recalls = _mapping(value["per_class_recall"], f"{path}.per_class_recall", set(class_support))
    for label, recall in recalls.items():
        if recall is not None:
            _number(recall, f"{path}.per_class_recall.{label}")
    matrix = value["confusion_matrix"]
    if not isinstance(matrix, list) or len(matrix) != len(class_support):
        _fail(f"{path}.confusion_matrix", "must be a square matrix matching class_support order")
    labels = list(class_support)
    for index, (row, label) in enumerate(zip(matrix, class_support, strict=True)):
        if not isinstance(row, list) or len(row) != len(class_support):
            _fail(f"{path}.confusion_matrix[{index}]", "must be a square matrix row")
        support = sum(_integer(cell, f"{path}.confusion_matrix[{index}]") for cell in row)
        if support != class_support[label]:
            _fail(f"{path}.confusion_matrix[{index}]", "row total must match class_support")
    total = sum(class_support.values())
    expected_accuracy = sum(matrix[index][index] for index in range(len(labels))) / total
    expected_recalls = {}
    expected_f1 = {}
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        support = class_support[label]
        predicted = sum(row[index] for row in matrix)
        expected_recalls[label] = true_positive / support if support else None
        denominator = 2 * true_positive + (predicted - true_positive) + (support - true_positive)
        expected_f1[label] = 2 * true_positive / denominator if denominator else None
    defined_recalls = [recall for recall in expected_recalls.values() if recall is not None]
    defined_f1 = [score for score in expected_f1.values() if score is not None]
    expected_summary = {
        "accuracy": expected_accuracy,
        "balanced_accuracy": sum(defined_recalls) / len(defined_recalls),
        "macro_f1": sum(defined_f1) / len(defined_f1),
    }
    for name, expected in expected_summary.items():
        if not math.isclose(value[name], expected, abs_tol=1e-8, rel_tol=1e-8):
            _fail(f"{path}.{name}", "differs from the confusion matrix")
    for label, expected in expected_recalls.items():
        actual = value["per_class_recall"][label]
        if expected is None:
            if actual is not None:
                _fail(f"{path}.per_class_recall.{label}", "must be null for zero class support")
        elif actual is None or not math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8):
            _fail(f"{path}.per_class_recall.{label}", "differs from the confusion matrix")


def _cohort_fields(value: dict, path: str) -> None:
    _integer(value["action_count"], f"{path}.action_count", 1)
    _integer(value["match_count"], f"{path}.match_count", 1)
    support = value["class_support"]
    if not isinstance(support, dict) or not support:
        _fail(f"{path}.class_support", "must be a non-empty object")
    normalized = {}
    for label, count in support.items():
        _string(label, f"{path}.class_support label")
        normalized[label] = _integer(count, f"{path}.class_support.{label}")
    if sum(normalized.values()) != value["action_count"]:
        _fail(f"{path}.class_support", "class supports must sum to action_count")
    if value["match_count"] > value["action_count"]:
        _fail(f"{path}.match_count", "cannot exceed action_count")


def _frozen_json_object(value: Any, path: str) -> None:
    if not isinstance(value, dict) or not value:
        _fail(path, "must be a non-empty object")
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ArtifactValidationError(f"{path}: must be finite JSON evidence") from error


def _evaluation(value: Any, path: str, split: str, frozen_test: bool = False) -> None:
    required = {"record", "cohort", "split", "task", "action_count", "match_count", "class_support", "metrics"}
    if frozen_test:
        required |= {
            "status",
            "frozen",
            "selection_frozen_before_evaluation",
            "frozen_at",
            "evaluated_at",
            "freeze_record",
            "evaluation_protocol",
            "decision_policy",
            "promotion_gates",
        }
    value = _mapping(value, path, required)
    if value["split"] != split:
        _fail(f"{path}.split", f"must be {split!r}")
    if value["task"] not in EVALUATION_LABELS:
        _fail(f"{path}.task", f"must be one of {sorted(EVALUATION_LABELS)}")
    _file_evidence(value["record"], f"{path}.record")
    _file_evidence(value["cohort"], f"{path}.cohort")
    _cohort_fields(value, path)
    _labels(list(value["class_support"]), f"{path}.class_support", EVALUATION_LABELS[value["task"]])
    _metrics(value["metrics"], f"{path}.metrics", value["class_support"])
    if frozen_test:
        if value["status"] != "evaluated":
            _fail(f"{path}.status", "a promoted artifact requires evaluated frozen-test evidence")
        _boolean(value["frozen"], f"{path}.frozen", True)
        _boolean(value["selection_frozen_before_evaluation"], f"{path}.selection_frozen_before_evaluation", True)
        frozen_at = _timestamp(value["frozen_at"], f"{path}.frozen_at")
        evaluated_at = _timestamp(value["evaluated_at"], f"{path}.evaluated_at")
        if frozen_at > evaluated_at:
            _fail(path, "frozen_at must not be later than evaluated_at")
        _file_evidence(value["freeze_record"], f"{path}.freeze_record")
        _frozen_json_object(value["evaluation_protocol"], f"{path}.evaluation_protocol")
        _frozen_json_object(value["promotion_gates"], f"{path}.promotion_gates")
        _frozen_json_object(value["decision_policy"], f"{path}.decision_policy")


def validate_promoted_artifact(document: Any) -> None:
    root = _mapping(
        document,
        "artifact",
        {
            "schema_version",
            "artifact_id",
            "status",
            "model_version",
            "model",
            "source",
            "preprocessing",
            "backbone",
            "available_view_policy",
            "evaluation",
            "calibration",
            "abstention",
            "limitations",
            "compatibility",
            "serving",
        },
    )
    if root["schema_version"] != PROMOTED_ARTIFACT_SCHEMA_VERSION:
        _fail("artifact.schema_version", f"must be {PROMOTED_ARTIFACT_SCHEMA_VERSION!r}")
    if root["status"] != "promoted":
        _fail("artifact.status", "must be 'promoted'; experimental runs are not deployment artifacts")
    if not isinstance(root["artifact_id"], str) or not _IDENTIFIER.fullmatch(root["artifact_id"]):
        _fail("artifact.artifact_id", "must be an explicit portable identifier")
    if not isinstance(root["model_version"], str) or not _SEMANTIC_VERSION.fullmatch(root["model_version"]):
        _fail("artifact.model_version", "must be a semantic version")

    model = _mapping(
        root["model"],
        "artifact.model",
        {"architecture", "format_version", "input_dim", "hidden_dim", "dropout", "pooling", "label_map", "joint_probability_rule"},
    )
    if model["architecture"] != "BoundaryVARModel":
        _fail("artifact.model.architecture", "this schema supports BoundaryVARModel only")
    if model["format_version"] != 1:
        _fail("artifact.model.format_version", "this package supports BoundaryVAR format_version 1 only")
    _integer(model["input_dim"], "artifact.model.input_dim", 1)
    _integer(model["hidden_dim"], "artifact.model.hidden_dim", 1)
    _number(model["dropout"], "artifact.model.dropout", 0.0, 1.0)
    if model["dropout"] >= 1.0:
        _fail("artifact.model.dropout", "must be in [0, 1)")
    if model["pooling"] not in {"max", "mean"}:
        _fail("artifact.model.pooling", "must be 'max' or 'mean'")
    label_map = _mapping(
        model["label_map"],
        "artifact.model.label_map",
        {"joint", "offence", "conditional_sanction"},
    )
    _labels(label_map["joint"], "artifact.model.label_map.joint", JOINT_LABELS)
    _labels(label_map["offence"], "artifact.model.label_map.offence", OFFENCE_LABELS)
    _labels(label_map["conditional_sanction"], "artifact.model.label_map.conditional_sanction", SANCTION_LABELS)
    expected_rule = "p(No Offence), p(Offence) * p(sanction | Offence)"
    if model["joint_probability_rule"] != expected_rule:
        _fail("artifact.model.joint_probability_rule", f"must exactly equal {expected_rule!r}")

    source = _mapping(
        root["source"],
        "artifact.source",
        {
            "run",
            "checkpoint",
            "checkpoint_format",
            "portable_config",
            "resolved_config",
            "source_record",
            "model_metadata",
            "caches",
            "code_revision",
            "source_files_sha256",
        },
    )
    run = _mapping(source["run"], "artifact.source.run", {"run_id", "record"})
    _string(run["run_id"], "artifact.source.run.run_id")
    _file_evidence(run["record"], "artifact.source.run.record")
    _file_evidence(source["checkpoint"], "artifact.source.checkpoint")
    if source["checkpoint_format"] != "safetensors":
        _fail("artifact.source.checkpoint_format", "must be 'safetensors'")
    for name in ("portable_config", "resolved_config", "source_record", "model_metadata"):
        _file_evidence(source[name], f"artifact.source.{name}")
    caches = _mapping(source["caches"], "artifact.source.caches", {"train", "validation"})
    for split, cache in caches.items():
        cache = _mapping(cache, f"artifact.source.caches.{split}", {"data", "provenance"})
        _file_evidence(cache["data"], f"artifact.source.caches.{split}.data")
        _file_evidence(cache["provenance"], f"artifact.source.caches.{split}.provenance")
    if not isinstance(source["code_revision"], str) or not _REVISION.fullmatch(source["code_revision"]):
        _fail("artifact.source.code_revision", "must be a full lowercase Git commit hash")
    source_hashes = source["source_files_sha256"]
    if not isinstance(source_hashes, dict) or not source_hashes:
        _fail("artifact.source.source_files_sha256", "must be a non-empty object")
    for name, digest in source_hashes.items():
        _string(name, "artifact.source.source_files_sha256 key")
        _hash(digest, f"artifact.source.source_files_sha256.{name}")

    preprocessing = _mapping(
        root["preprocessing"],
        "artifact.preprocessing",
        {"version", "decoder", "transform"},
    )
    _string(preprocessing["version"], "artifact.preprocessing.version")
    if preprocessing["decoder"] != SUPPORTED_DECODER:
        _fail("artifact.preprocessing.decoder", f"must be {SUPPORTED_DECODER!r}")
    transform = _mapping(
        preprocessing["transform"],
        "artifact.preprocessing.transform",
        {"class", "is_train", "num_frames", "frame_size", "mean", "std"},
    )
    if transform["class"] != "VideoTransform":
        _fail("artifact.preprocessing.transform.class", "must be 'VideoTransform'")
    _boolean(transform["is_train"], "artifact.preprocessing.transform.is_train", False)
    _integer(transform["num_frames"], "artifact.preprocessing.transform.num_frames", 1)
    _integer(transform["frame_size"], "artifact.preprocessing.transform.frame_size", 1)
    for name, expected in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
        if transform[name] != expected:
            _fail(f"artifact.preprocessing.transform.{name}", f"must exactly equal {expected!r}")

    backbone = _mapping(
        root["backbone"],
        "artifact.backbone",
        {"name", "requested_revision", "resolved_revision", "local_sha256", "hidden_size", "frozen"},
        {"local_files", "revision_source"},
    )
    _string(backbone["name"], "artifact.backbone.name")
    if backbone.get("revision_source") is not None:
        _string(backbone["revision_source"], "artifact.backbone.revision_source")
    for name in ("requested_revision", "resolved_revision"):
        revision = backbone[name]
        if revision is not None and (not isinstance(revision, str) or not _REVISION.fullmatch(revision)):
            _fail(f"artifact.backbone.{name}", "must be null or a full lowercase commit hash")
    if backbone["local_sha256"] is not None:
        _hash(backbone["local_sha256"], "artifact.backbone.local_sha256")
        local_files = backbone.get("local_files")
        if not isinstance(local_files, dict) or not local_files:
            _fail("artifact.backbone.local_files", "a local backbone requires content hashes for every identity file")
        for name, digest in local_files.items():
            _string(name, "artifact.backbone.local_files key")
            _hash(digest, f"artifact.backbone.local_files.{name}")
    elif backbone.get("local_files") is not None:
        _fail("artifact.backbone.local_files", "must be omitted or null without local_sha256")
    if backbone["resolved_revision"] is None and backbone["local_sha256"] is None:
        _fail("artifact.backbone", "requires a resolved remote revision or content-hashed local backbone")
    _integer(backbone["hidden_size"], "artifact.backbone.hidden_size", 1)
    if backbone["hidden_size"] != model["input_dim"]:
        _fail("artifact.backbone.hidden_size", "must equal artifact.model.input_dim")
    _boolean(backbone["frozen"], "artifact.backbone.frozen", True)

    policy = _mapping(
        root["available_view_policy"],
        "artifact.available_view_policy",
        {"version", "min_views", "max_views", "missing_views", "view_order"},
    )
    _string(policy["version"], "artifact.available_view_policy.version")
    minimum = _integer(policy["min_views"], "artifact.available_view_policy.min_views", 1)
    maximum = _integer(policy["max_views"], "artifact.available_view_policy.max_views", 1)
    if minimum > maximum:
        _fail("artifact.available_view_policy", "min_views cannot exceed max_views")
    if policy["missing_views"] != "omit":
        _fail("artifact.available_view_policy.missing_views", "this inference implementation supports 'omit' only")
    if policy["view_order"] != "request_order":
        _fail("artifact.available_view_policy.view_order", "this inference implementation supports 'request_order' only")

    evaluation = _mapping(root["evaluation"], "artifact.evaluation", {"validation", "frozen_test"})
    _evaluation(evaluation["validation"], "artifact.evaluation.validation", "validation")
    _evaluation(evaluation["frozen_test"], "artifact.evaluation.frozen_test", "test", frozen_test=True)

    calibration = _mapping(
        root["calibration"],
        "artifact.calibration",
        {"version", "method", "parameters", "selection_cohort"},
    )
    _string(calibration["version"], "artifact.calibration.version")
    if calibration["method"] != "offence_sanction_temperature":
        _fail(
            "artifact.calibration.method",
            "must be 'offence_sanction_temperature'; unspecified calibration algorithms are non-deployable",
        )
    _file_evidence(calibration["parameters"], "artifact.calibration.parameters")
    _file_evidence(calibration["selection_cohort"], "artifact.calibration.selection_cohort")
    abstention = _mapping(
        root["abstention"],
        "artifact.abstention",
        {"version", "method", "thresholds", "selection_cohort"},
    )
    _string(abstention["version"], "artifact.abstention.version")
    if abstention["method"] != "max_joint_confidence":
        _fail("artifact.abstention.method", "must be 'max_joint_confidence'")
    thresholds = abstention["thresholds"]
    if not isinstance(thresholds, dict) or set(thresholds) != {"min_joint_confidence"}:
        _fail("artifact.abstention.thresholds", "must contain exactly min_joint_confidence")
    _number(thresholds["min_joint_confidence"], "artifact.abstention.thresholds.min_joint_confidence")
    _file_evidence(abstention["selection_cohort"], "artifact.abstention.selection_cohort")

    limitations = root["limitations"]
    if not isinstance(limitations, list) or not limitations:
        _fail("artifact.limitations", "must contain at least one known limitation")
    for index, limitation in enumerate(limitations):
        _string(limitation, f"artifact.limitations[{index}]")
    compatibility = _mapping(
        root["compatibility"],
        "artifact.compatibility",
        {"prediction_schema_version", "review_export_schema_version"},
    )
    if compatibility["prediction_schema_version"] != PREDICTION_SCHEMA_VERSION:
        _fail("artifact.compatibility.prediction_schema_version", "is incompatible with this package")
    if compatibility["review_export_schema_version"] != REVIEW_EXPORT_SCHEMA_VERSION:
        _fail("artifact.compatibility.review_export_schema_version", "is incompatible with this package")
    serving = _mapping(root["serving"], "artifact.serving", {"version", "source_files_sha256"})
    if serving["version"] != SERVING_IMPLEMENTATION_VERSION:
        _fail("artifact.serving.version", f"must be {SERVING_IMPLEMENTATION_VERSION!r}")
    validate_serving_source(serving)

    frozen = evaluation["frozen_test"]
    expected_decision_policy = {
        "joint": "emitted_joint_argmax",
        "abstention": "max_joint_confidence",
        "min_joint_confidence": abstention["thresholds"]["min_joint_confidence"],
        "probability_status": "temperature_scaled",
    }
    if frozen["decision_policy"] != expected_decision_policy:
        _fail("artifact.evaluation.frozen_test.decision_policy", "differs from the executable promoted decision rule")
    validate_promoted_head_source(root)


def promoted_artifact_schema() -> dict:
    def obj(required: list[str], properties: dict) -> dict:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": required,
            "properties": properties,
        }

    text = {"type": "string", "minLength": 1}
    digest = {"type": "string", "pattern": f"^{_HASH.pattern}$"}
    revision = {"type": ["string", "null"], "pattern": f"^{_REVISION.pattern}$"}
    file_evidence = obj(["path", "sha256"], {"path": text, "sha256": digest})
    cache_evidence = obj(
        ["data", "provenance"],
        {"data": file_evidence, "provenance": file_evidence},
    )
    cohort_fields = {
        "split": text,
        "action_count": {"type": "integer", "minimum": 1},
        "match_count": {"type": "integer", "minimum": 1},
        "class_support": {
            "type": "object",
            "minProperties": 1,
            "additionalProperties": {"type": "integer", "minimum": 0},
        },
    }
    metrics = obj(
        ["accuracy", "balanced_accuracy", "macro_f1", "per_class_recall", "confusion_matrix"],
        {
            "accuracy": {"type": "number", "minimum": 0, "maximum": 1},
            "balanced_accuracy": {"type": "number", "minimum": 0, "maximum": 1},
            "macro_f1": {"type": "number", "minimum": 0, "maximum": 1},
            "per_class_recall": {
                "type": "object",
                "additionalProperties": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
            },
            "confusion_matrix": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer", "minimum": 0}},
            },
        },
    )
    validation_evaluation = obj(
        ["record", "cohort", "split", "task", "action_count", "match_count", "class_support", "metrics"],
        {
            "record": file_evidence,
            "cohort": file_evidence,
            **cohort_fields,
            "split": {"const": "validation"},
            "task": {"enum": list(EVALUATION_LABELS)},
            "metrics": metrics,
        },
    )
    frozen_test_evaluation = obj(
        [
            "record",
            "cohort",
            "split",
            "task",
            "action_count",
            "match_count",
            "class_support",
            "metrics",
            "status",
            "frozen",
            "selection_frozen_before_evaluation",
            "frozen_at",
            "evaluated_at",
            "freeze_record",
            "evaluation_protocol",
            "decision_policy",
            "promotion_gates",
        ],
        {
            "record": file_evidence,
            "cohort": file_evidence,
            **cohort_fields,
            "split": {"const": "test"},
            "task": {"enum": list(EVALUATION_LABELS)},
            "metrics": metrics,
            "status": {"const": "evaluated"},
            "frozen": {"const": True},
            "selection_frozen_before_evaluation": {"const": True},
            "frozen_at": text,
            "evaluated_at": text,
            "freeze_record": file_evidence,
            "evaluation_protocol": {"type": "object", "minProperties": 1},
            "decision_policy": {"type": "object", "minProperties": 1},
            "promotion_gates": {"type": "object", "minProperties": 1},
        },
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": PROMOTED_ARTIFACT_SCHEMA_VERSION,
        "title": "RefereeVision promoted BoundaryVAR artifact",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "schema_version",
            "artifact_id",
            "status",
            "model_version",
            "model",
            "source",
            "preprocessing",
            "backbone",
            "available_view_policy",
            "evaluation",
            "calibration",
            "abstention",
            "limitations",
            "compatibility",
            "serving",
        ],
        "properties": {
            "schema_version": {"const": PROMOTED_ARTIFACT_SCHEMA_VERSION},
            "artifact_id": {"type": "string", "pattern": f"^{_IDENTIFIER.pattern}$"},
            "status": {"const": "promoted"},
            "model_version": {"type": "string", "pattern": f"^{_SEMANTIC_VERSION.pattern}$"},
            "model": obj(
                ["architecture", "format_version", "input_dim", "hidden_dim", "dropout", "pooling", "label_map", "joint_probability_rule"],
                {
                    "architecture": {"const": "BoundaryVARModel"},
                    "format_version": {"const": 1},
                    "input_dim": {"type": "integer", "minimum": 1},
                    "hidden_dim": {"type": "integer", "minimum": 1},
                    "dropout": {"type": "number", "minimum": 0, "exclusiveMaximum": 1},
                    "pooling": {"enum": ["max", "mean"]},
                    "label_map": obj(
                        ["joint", "offence", "conditional_sanction"],
                        {
                            "joint": {"const": JOINT_LABELS},
                            "offence": {"const": OFFENCE_LABELS},
                            "conditional_sanction": {"const": SANCTION_LABELS},
                        },
                    ),
                    "joint_probability_rule": {"const": "p(No Offence), p(Offence) * p(sanction | Offence)"},
                },
            ),
            "source": obj(
                [
                    "run",
                    "checkpoint",
                    "checkpoint_format",
                    "portable_config",
                    "resolved_config",
                    "source_record",
                    "model_metadata",
                    "caches",
                    "code_revision",
                    "source_files_sha256",
                ],
                {
                    "run": obj(
                        ["run_id", "record"],
                        {"run_id": text, "record": file_evidence},
                    ),
                    "checkpoint": file_evidence,
                    "checkpoint_format": {"const": "safetensors"},
                    "portable_config": file_evidence,
                    "resolved_config": file_evidence,
                    "source_record": file_evidence,
                    "model_metadata": file_evidence,
                    "caches": obj(
                        ["train", "validation"],
                        {"train": cache_evidence, "validation": cache_evidence},
                    ),
                    "code_revision": {"type": "string", "pattern": f"^{_REVISION.pattern}$"},
                    "source_files_sha256": {
                        "type": "object",
                        "minProperties": 1,
                        "additionalProperties": digest,
                    },
                },
            ),
            "preprocessing": obj(
                ["version", "decoder", "transform"],
                {
                    "version": text,
                    "decoder": {"const": SUPPORTED_DECODER},
                    "transform": obj(
                        ["class", "is_train", "num_frames", "frame_size", "mean", "std"],
                        {
                            "class": {"const": "VideoTransform"},
                            "is_train": {"const": False},
                            "num_frames": {"type": "integer", "minimum": 1},
                            "frame_size": {"type": "integer", "minimum": 1},
                            "mean": {"const": [0.485, 0.456, 0.406]},
                            "std": {"const": [0.229, 0.224, 0.225]},
                        },
                    ),
                },
            ),
            "backbone": obj(
                ["name", "requested_revision", "resolved_revision", "local_sha256", "hidden_size", "frozen"],
                {
                    "name": text,
                    "requested_revision": revision,
                    "resolved_revision": revision,
                    "local_sha256": {"type": ["string", "null"], "pattern": f"^{_HASH.pattern}$"},
                    "local_files": {
                        "type": ["object", "null"],
                        "minProperties": 1,
                        "additionalProperties": digest,
                    },
                    "revision_source": {"type": ["string", "null"]},
                    "hidden_size": {"type": "integer", "minimum": 1},
                    "frozen": {"const": True},
                },
            ),
            "available_view_policy": obj(
                ["version", "min_views", "max_views", "missing_views", "view_order"],
                {
                    "version": text,
                    "min_views": {"type": "integer", "minimum": 1},
                    "max_views": {"type": "integer", "minimum": 1},
                    "missing_views": {"const": "omit"},
                    "view_order": {"const": "request_order"},
                },
            ),
            "evaluation": obj(
                ["validation", "frozen_test"],
                {"validation": validation_evaluation, "frozen_test": frozen_test_evaluation},
            ),
            "calibration": obj(
                ["version", "method", "parameters", "selection_cohort"],
                {
                    "version": text,
                    "method": {"const": "offence_sanction_temperature"},
                    "parameters": file_evidence,
                    "selection_cohort": file_evidence,
                },
            ),
            "abstention": obj(
                ["version", "method", "thresholds", "selection_cohort"],
                {
                    "version": text,
                    "method": {"const": "max_joint_confidence"},
                    "thresholds": obj(
                        ["min_joint_confidence"],
                        {"min_joint_confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                    ),
                    "selection_cohort": file_evidence,
                },
            ),
            "limitations": {"type": "array", "minItems": 1, "items": text},
            "compatibility": obj(
                ["prediction_schema_version", "review_export_schema_version"],
                {
                    "prediction_schema_version": {"const": PREDICTION_SCHEMA_VERSION},
                    "review_export_schema_version": {"const": REVIEW_EXPORT_SCHEMA_VERSION},
                },
            ),
            "serving": obj(
                ["version", "source_files_sha256"],
                {
                    "version": {"const": SERVING_IMPLEMENTATION_VERSION},
                    "source_files_sha256": {
                        "type": "object",
                        "required": list(SERVING_SOURCE_FILES),
                        "additionalProperties": False,
                        "properties": {name: digest for name in SERVING_SOURCE_FILES},
                    },
                },
            ),
        },
    }


@dataclass(frozen=True)
class PromotedArtifact:
    manifest_path: Path
    document: dict
    evidence_paths: dict[str, Path]
    calibration_parameters: dict

    @property
    def artifact_id(self) -> str:
        return self.document["artifact_id"]

    @property
    def checkpoint_path(self) -> Path:
        return self.evidence_paths["source.checkpoint"]

    def public_provenance(self) -> dict:
        source = self.document["source"]
        return {
            "artifact_kind": "promoted_artifact",
            "deployment_status": "promoted",
            "artifact_id": self.artifact_id,
            "model_version": self.document["model_version"],
            "run_id": source["run"]["run_id"],
            "checkpoint_name": PurePosixPath(source["checkpoint"]["path"]).name,
            "checkpoint_sha256": source["checkpoint"]["sha256"],
            "portable_config_sha256": source["portable_config"]["sha256"],
            "resolved_config_sha256": source["resolved_config"]["sha256"],
            "code_revision": source["code_revision"],
            "source_files_sha256": dict(source["source_files_sha256"]),
            "preprocessing_version": self.document["preprocessing"]["version"],
            "backbone": dict(self.document["backbone"]),
            "calibration_version": self.document["calibration"]["version"],
            "abstention_version": self.document["abstention"]["version"],
            "serving_version": self.document["serving"]["version"],
            "serving_source_files_sha256": dict(self.document["serving"]["source_files_sha256"]),
        }


def _read_json(path: Path) -> dict:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ArtifactValidationError(f"{path}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle, object_pairs_hook=unique_object)
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactValidationError(f"Cannot read JSON evidence {path}: {error}") from error
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{path}: evidence must be a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_serving_source(serving: dict) -> None:
    hashes = serving.get("source_files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(SERVING_SOURCE_FILES):
        raise ArtifactValidationError(
            f"artifact.serving.source_files_sha256: requires exactly {list(SERVING_SOURCE_FILES)}"
        )
    package_dir = Path(__file__).resolve().parent
    for name in SERVING_SOURCE_FILES:
        _hash(hashes[name], f"artifact.serving.source_files_sha256.{name}")
        if _sha256(package_dir / name) != hashes[name]:
            raise ArtifactValidationError(
                f"artifact.serving.source_files_sha256.{name}: current serving implementation differs"
            )


def validate_promoted_head_source(document: dict) -> None:
    training = {}
    for name, digest in document["source"]["source_files_sha256"].items():
        basename = PurePosixPath(str(name).replace("\\", "/")).name
        if basename in training and training[basename] != digest:
            raise ArtifactValidationError(f"artifact.source.source_files_sha256: ambiguous hashes for {basename}")
        training[basename] = digest
    serving = document["serving"]["source_files_sha256"]
    for name in ("boundary_model.py", "objectives.py"):
        if training.get(name) != serving[name]:
            raise ArtifactValidationError(
                f"artifact.source.source_files_sha256: training and serving hashes differ for {name}"
            )


def _resolve_evidence(manifest_path: Path, evidence: dict, name: str) -> Path:
    relative = PurePosixPath(evidence["path"])
    candidate = manifest_path.parent.joinpath(*relative.parts)
    if candidate.is_symlink():
        raise ArtifactValidationError(f"{name}: symbolic-link evidence is not portable")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(manifest_path.parent.resolve())
    except ValueError as error:
        raise ArtifactValidationError(f"{name}: evidence escapes the manifest directory") from error
    if not resolved.is_file():
        raise ArtifactValidationError(f"{name}: evidence file does not exist: {candidate}")
    if _sha256(resolved) != evidence["sha256"]:
        raise ArtifactValidationError(f"{name}: evidence SHA256 does not match the manifest")
    return resolved


def _validate_cohort(cohort: dict, expected: dict, path: str, source: dict) -> None:
    for name in ("split", "action_count", "match_count", "class_support"):
        if cohort.get(name) != expected[name]:
            raise ArtifactValidationError(f"{path}: {name} differs from its manifest/evaluation record")
    if cohort.get("run_id") != source["run"]["run_id"] or cohort.get("checkpoint_sha256") != source["checkpoint"]["sha256"]:
        raise ArtifactValidationError(f"{path}: cohort is not bound to the promoted run and checkpoint")
    if "task" in expected and (
        cohort.get("task") != expected["task"] or cohort.get("labels") != EVALUATION_LABELS[expected["task"]]
    ):
        raise ArtifactValidationError(f"{path}: task or label map differs from the evaluation")
    actions = cohort.get("actions")
    if not isinstance(actions, list) or len(actions) != expected["action_count"]:
        raise ArtifactValidationError(f"{path}: actions must contain exactly action_count entries")
    action_keys = set()
    match_ids = set()
    support = {label: 0 for label in expected["class_support"]}
    for index, action in enumerate(actions):
        if not isinstance(action, dict) or set(action) != {"action_id", "match_id", "label"}:
            raise ArtifactValidationError(f"{path}.actions[{index}]: requires action_id, match_id, and label")
        action_id = action["action_id"]
        match_id = action["match_id"]
        label = action["label"]
        if not isinstance(action_id, str) or not action_id or not isinstance(match_id, str) or not match_id:
            raise ArtifactValidationError(f"{path}.actions[{index}]: action_id and match_id must be non-empty strings")
        action_key = (cohort["split"], action_id)
        if action_key in action_keys:
            raise ArtifactValidationError(f"{path}: duplicate (split, action_id) {action_key!r}")
        if label not in support:
            raise ArtifactValidationError(f"{path}.actions[{index}]: label is absent from class_support")
        action_keys.add(action_key)
        match_ids.add(match_id)
        support[label] += 1
    if len(match_ids) != expected["match_count"] or support != expected["class_support"]:
        raise ArtifactValidationError(f"{path}: action rows do not reproduce match_count and class_support")


def _validate_record_binding(document: dict, evaluation: dict, record: dict, cohort: dict, path: str) -> None:
    source = document["source"]
    for name in ("split", "action_count", "match_count", "class_support"):
        if record.get(name) != evaluation[name]:
            raise ArtifactValidationError(f"{path}: {name} differs from the evaluation record evidence")
    _validate_cohort(cohort, evaluation, f"{path}.cohort", source)
    if record.get("metrics") != evaluation["metrics"]:
        raise ArtifactValidationError(f"{path}: metrics differ from the evaluation record evidence")
    expected_bindings = {
        "run_id": source["run"]["run_id"],
        "checkpoint_sha256": source["checkpoint"]["sha256"],
        "portable_config_sha256": source["portable_config"]["sha256"],
        "resolved_config_sha256": source["resolved_config"]["sha256"],
        "model": document["model"],
        "preprocessing": document["preprocessing"],
        "backbone": document["backbone"],
        "available_view_policy": document["available_view_policy"],
        "calibration": document["calibration"],
        "abstention": document["abstention"],
        "cohort_sha256": evaluation["cohort"]["sha256"],
        "task": evaluation["task"],
        "labels": EVALUATION_LABELS[evaluation["task"]],
    }
    for name, expected in expected_bindings.items():
        if record.get(name) != expected:
            raise ArtifactValidationError(f"{path}.record: {name} is not bound to the promoted manifest")
    if path.endswith("frozen_test"):
        for name in (
            "status",
            "frozen",
            "selection_frozen_before_evaluation",
            "frozen_at",
            "evaluated_at",
            "evaluation_protocol",
            "decision_policy",
            "promotion_gates",
        ):
            if record.get(name) != evaluation[name]:
                raise ArtifactValidationError(f"{path}.record: {name} differs from the manifest")
        if record.get("freeze_record_sha256") != evaluation["freeze_record"]["sha256"]:
            raise ArtifactValidationError(f"{path}.record: freeze_record_sha256 differs from the manifest")


def _validate_selection_cohort(cohort: dict, path: str, source: dict) -> None:
    allowed_splits = {"train", "train_calibration", "calibration"}
    if path == "abstention.selection_cohort":
        allowed_splits.add("validation")
    if cohort.get("split") not in allowed_splits:
        raise ArtifactValidationError(f"{path}: split is not allowed for this selection role")
    _integer(cohort.get("action_count"), f"{path}.action_count", 1)
    _integer(cohort.get("match_count"), f"{path}.match_count", 1)
    if not isinstance(cohort.get("class_support"), dict) or not cohort["class_support"]:
        raise ArtifactValidationError(f"{path}: selection cohort requires class_support")
    _validate_cohort(cohort, cohort, path, source)


def _validate_test_isolation(cohorts: dict[str, dict]) -> None:
    test_cohort = cohorts["evaluation.frozen_test.cohort"]
    test_rows = test_cohort["actions"]
    test_actions = {(test_cohort["split"], row["action_id"]) for row in test_rows}
    test_matches = {row["match_id"] for row in test_rows}
    names = (
        "evaluation.validation.cohort",
        "calibration.selection_cohort",
        "abstention.selection_cohort",
    )
    for name in names:
        cohort = cohorts[name]
        rows = cohort["actions"]
        action_keys = {(cohort["split"], row["action_id"]) for row in rows}
        if test_actions & action_keys or test_matches & {row["match_id"] for row in rows}:
            raise ArtifactValidationError(f"{name}: selection cohort overlaps frozen-test actions or matches")


def _validate_cache_binding(
    document: dict,
    split: str,
    data_path: Path,
    provenance_path: Path,
    run_cache: dict,
    source_cache: dict,
) -> tuple[int, int]:
    path = f"source.caches.{split}"
    if run_cache != source_cache:
        raise ArtifactValidationError(f"{path}: run.json and source.json cache records differ")
    evidence = document["source"]["caches"][split]
    if (
        run_cache.get("sha256") != evidence["data"]["sha256"]
        or run_cache.get("sidecar", {}).get("sha256") != evidence["provenance"]["sha256"]
    ):
        raise ArtifactValidationError(f"{path}: NPZ or sidecar hash differs from run/source records")
    provenance = _read_json(provenance_path)
    identity = provenance.get("cache_identity")
    if not isinstance(identity, dict) or identity.get("split") != split or provenance.get("split") != split:
        raise ArtifactValidationError(f"{path}: cache provenance split differs")
    if provenance.get("cache_file") != data_path.name or Path(str(run_cache.get("path", ""))).name != data_path.name:
        raise ArtifactValidationError(f"{path}: cache file name differs from provenance/run record")
    if Path(str(run_cache.get("sidecar", {}).get("path", ""))).name != provenance_path.name:
        raise ArtifactValidationError(f"{path}: sidecar file name differs from run record")
    if provenance.get("partial") is not False or provenance.get("smoke_cache") is not False:
        raise ArtifactValidationError(f"{path}: promoted caches must be complete non-smoke artifacts")
    with np.load(data_path, allow_pickle=False) as arrays:
        for name in ("cache_id", "embeddings", "view_mask"):
            if name not in arrays.files:
                raise ArtifactValidationError(f"{path}: NPZ lacks {name}")
        cache_id = str(arrays["cache_id"].reshape(-1)[0])
        embeddings = arrays["embeddings"]
        view_mask = arrays["view_mask"]
        if embeddings.ndim != 3 or view_mask.shape != embeddings.shape[:2] or view_mask.dtype != np.bool_:
            raise ArtifactValidationError(f"{path}: invalid embeddings/view_mask arrays")
        if embeddings.dtype != np.float32 or not view_mask.any(axis=1).all():
            raise ArtifactValidationError(f"{path}: promoted embeddings require float32 and nonempty view masks")
        counts = view_mask.sum(axis=1)
        minimum, maximum = int(counts.min()), int(counts.max())
        shape = list(embeddings.shape)
        if (
            run_cache.get("cache_id") != cache_id
            or provenance.get("cache_sha256") != cache_id
            or run_cache.get("embedding_shape") != shape
            or provenance.get("shapes", {}).get("embeddings") != shape
            or provenance.get("shapes", {}).get("view_mask") != list(view_mask.shape)
            or provenance.get("counts", {}).get("max_views") != int(view_mask.shape[1])
            or provenance.get("counts", {}).get("valid_views") != int(view_mask.sum())
            or run_cache.get("actions") != int(view_mask.shape[0])
        ):
            raise ArtifactValidationError(f"{path}: cache identity, shapes, or counts differ")
        if shape[-1] != document["model"]["input_dim"]:
            raise ArtifactValidationError(f"{path}: embedding dimension differs from the promoted head")
    if provenance.get("storage", {}).get("embedding_storage_dtype") != "float32":
        raise ArtifactValidationError(f"{path}: cache storage dtype must be float32")
    if identity.get("transform") != document["preprocessing"]["transform"] or provenance.get("transform") != identity["transform"]:
        raise ArtifactValidationError(f"{path}: VideoTransform evidence differs from promoted preprocessing")
    backbone = {
        **identity.get("backbone", {}),
        "hidden_size": provenance.get("backbone", {}).get("hidden_size"),
        "frozen": provenance.get("backbone", {}).get("frozen"),
    }
    if backbone != document["backbone"] or provenance.get("backbone") != document["backbone"]:
        raise ArtifactValidationError(f"{path}: backbone evidence differs from promoted backbone")
    expected_version = f"VideoTransform/cache-schema-{provenance.get('cache_schema_version')}"
    if document["preprocessing"]["version"] != expected_version:
        raise ArtifactValidationError(f"{path}: preprocessing version differs from cache schema")
    extraction = identity.get("extraction_code", {}).get("source_sha256", {})
    compatibility = run_cache.get("extraction_compatibility", {})
    if (
        compatibility.get("backbone") != identity.get("backbone")
        or compatibility.get("transform") != identity.get("transform")
        or compatibility.get("extraction_code_hashes") != extraction
        or compatibility.get("resolved_backbone") is None
    ):
        raise ArtifactValidationError(f"{path}: run cache compatibility evidence differs from its sidecar")
    serving_hashes = document["serving"]["source_files_sha256"]
    for name in ("features.py", "transforms.py", "video.py"):
        if extraction.get(name) != serving_hashes[name]:
            raise ArtifactValidationError(f"{path}: cached extraction implementation differs from serving")
    return minimum, maximum


def load_promoted_artifact(path: str | Path) -> PromotedArtifact:
    manifest_path = Path(path).expanduser().resolve()
    if not manifest_path.is_file():
        raise ArtifactValidationError("Promotion requires an explicit manifest file, never a run directory search")
    document = _read_json(manifest_path)
    validate_promoted_artifact(document)
    source = document["source"]
    references = {
        "source.run.record": source["run"]["record"],
        "source.checkpoint": source["checkpoint"],
        "source.portable_config": source["portable_config"],
        "source.resolved_config": source["resolved_config"],
        "source.source_record": source["source_record"],
        "source.model_metadata": source["model_metadata"],
        "calibration.parameters": document["calibration"]["parameters"],
        "calibration.selection_cohort": document["calibration"]["selection_cohort"],
        "abstention.selection_cohort": document["abstention"]["selection_cohort"],
    }
    for split in ("train", "validation"):
        cache = source["caches"][split]
        references[f"source.caches.{split}.data"] = cache["data"]
        references[f"source.caches.{split}.provenance"] = cache["provenance"]
    for split in ("validation", "frozen_test"):
        references[f"evaluation.{split}.record"] = document["evaluation"][split]["record"]
        references[f"evaluation.{split}.cohort"] = document["evaluation"][split]["cohort"]
    references["evaluation.frozen_test.freeze_record"] = document["evaluation"]["frozen_test"]["freeze_record"]
    evidence_paths = {
        name: _resolve_evidence(manifest_path, evidence, name) for name, evidence in references.items()
    }

    run = _read_json(evidence_paths["source.run.record"])
    if run.get("run_id") != source["run"]["run_id"]:
        raise ArtifactValidationError("source.run: run_id differs from run.json")
    if run.get("smoke") is not False or run.get("pipeline_validation_only") is not False:
        raise ArtifactValidationError("source.run: smoke or pipeline-validation runs cannot be promoted")
    if evidence_paths["source.checkpoint"].parent != evidence_paths["source.run.record"].parent:
        raise ArtifactValidationError("source.checkpoint: must reside in the same explicit run directory as run.json")
    checkpoint_name = evidence_paths["source.checkpoint"].name
    allowed_checkpoints = {run.get("best_checkpoint"), run.get("final_checkpoint")}
    if checkpoint_name not in allowed_checkpoints:
        raise ArtifactValidationError("source.checkpoint: must be an explicit best or final checkpoint recorded by the run")
    if checkpoint_name == run.get("best_checkpoint") and (
        run.get("best_checkpoint_restored") is not True or run.get("best_epoch") is None
    ):
        raise ArtifactValidationError("source.checkpoint: selected best checkpoint is incomplete")
    run_source = run.get("source")
    if not isinstance(run_source, dict):
        raise ArtifactValidationError("source.run.record: missing source provenance")
    if run_source.get("code_revision") != source["code_revision"]:
        raise ArtifactValidationError("source.code_revision: differs from run.json")
    if run_source.get("config_sha256") != source["portable_config"]["sha256"]:
        raise ArtifactValidationError("source.portable_config: SHA256 differs from run.json")
    source_record = _read_json(evidence_paths["source.source_record"])
    if source_record.get("source_files_sha256") != source["source_files_sha256"]:
        raise ArtifactValidationError("source.source_files_sha256: differs from source.json")
    if (
        source_record.get("code_revision") != source["code_revision"]
        or source_record.get("config_sha256") != source["portable_config"]["sha256"]
    ):
        raise ArtifactValidationError("source.source_record: code revision or portable config differs from the manifest")

    try:
        with evidence_paths["source.resolved_config"].open(encoding="utf-8") as handle:
            resolved_config = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError) as error:
        raise ArtifactValidationError(f"source.resolved_config: invalid YAML evidence: {error}") from error
    if not isinstance(resolved_config, dict):
        raise ArtifactValidationError("source.resolved_config: config evidence must be a mapping")
    metadata = _read_json(evidence_paths["source.model_metadata"])
    expected_model = {
        "architecture": metadata.get("architecture"),
        "format_version": metadata.get("format_version"),
        "input_dim": metadata.get("input_dim"),
        "hidden_dim": metadata.get("hidden_dim"),
        "dropout": metadata.get("dropout"),
        "pooling": metadata.get("pooling"),
        "label_map": {
            "joint": metadata.get("joint_classes"),
            "offence": metadata.get("offence_classes"),
            "conditional_sanction": metadata.get("conditional_sanction_classes"),
        },
        "joint_probability_rule": metadata.get("joint_probability_rule"),
    }
    if document["model"] != expected_model:
        raise ArtifactValidationError("source.model_metadata: promoted head differs from model_metadata.json")
    if metadata.get("checkpoint_format") != "safetensors" or metadata.get("checkpoint") not in allowed_checkpoints:
        raise ArtifactValidationError("source.model_metadata: checkpoint identity differs from the promoted checkpoint")
    if run.get("method") != metadata.get("method"):
        raise ArtifactValidationError("source.model_metadata: training method differs from run.json")
    resolved_model = resolved_config.get("model", {})
    for name in ("input_dim", "hidden_dim", "dropout", "pooling"):
        if resolved_model.get(name) != metadata.get(name):
            raise ArtifactValidationError(f"source.resolved_config: head model.{name} differs from model_metadata.json")

    cache_view_ranges = {}
    for split in ("train", "validation"):
        cache_view_ranges[split] = _validate_cache_binding(
            document,
            split,
            evidence_paths[f"source.caches.{split}.data"],
            evidence_paths[f"source.caches.{split}.provenance"],
            run.get("caches", {}).get(split, {}),
            source_record.get(f"{split}_cache", {}),
        )
    policy = document["available_view_policy"]
    if (
        policy["min_views"] != min(value[0] for value in cache_view_ranges.values())
        or policy["max_views"] != max(value[1] for value in cache_view_ranges.values())
    ):
        raise ArtifactValidationError("available_view_policy: min/max views differ from train/validation caches")

    cohorts = {}
    for split in ("validation", "frozen_test"):
        evaluation = document["evaluation"][split]
        record = _read_json(evidence_paths[f"evaluation.{split}.record"])
        cohort = _read_json(evidence_paths[f"evaluation.{split}.cohort"])
        cohorts[f"evaluation.{split}.cohort"] = cohort
        _validate_record_binding(document, evaluation, record, cohort, f"evaluation.{split}")
    calibration = _read_json(evidence_paths["calibration.parameters"])
    calibration_fields = {
        "version",
        "method",
        "offence_temperature",
        "sanction_temperature",
        "run_id",
        "checkpoint_sha256",
        "selection_cohort_sha256",
    }
    if set(calibration) != calibration_fields:
        raise ArtifactValidationError(f"calibration.parameters: requires exactly {sorted(calibration_fields)}")
    if (
        calibration.get("version") != document["calibration"]["version"]
        or calibration.get("method") != document["calibration"]["method"]
        or calibration.get("run_id") != source["run"]["run_id"]
        or calibration.get("checkpoint_sha256") != source["checkpoint"]["sha256"]
        or calibration.get("selection_cohort_sha256") != document["calibration"]["selection_cohort"]["sha256"]
    ):
        raise ArtifactValidationError("calibration.parameters: identity or selection cohort differs from the manifest")
    for name in ("offence_temperature", "sanction_temperature"):
        value = calibration[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ArtifactValidationError(f"calibration.parameters: {name} must be a finite positive number")
    for name in ("calibration.selection_cohort", "abstention.selection_cohort"):
        cohort = _read_json(evidence_paths[name])
        cohorts[name] = cohort
        _validate_selection_cohort(cohort, name, source)
    _validate_test_isolation(cohorts)

    frozen = document["evaluation"]["frozen_test"]
    freeze = _read_json(evidence_paths["evaluation.frozen_test.freeze_record"])
    expected_freeze = {
        "status": "frozen",
        "frozen_at": frozen["frozen_at"],
        "run_id": source["run"]["run_id"],
        "checkpoint_sha256": source["checkpoint"]["sha256"],
        "portable_config_sha256": source["portable_config"]["sha256"],
        "resolved_config_sha256": source["resolved_config"]["sha256"],
        "model": document["model"],
        "preprocessing": document["preprocessing"],
        "backbone": document["backbone"],
        "available_view_policy": document["available_view_policy"],
        "calibration": document["calibration"],
        "calibration_parameters_sha256": document["calibration"]["parameters"]["sha256"],
        "abstention": document["abstention"],
        "validation_record_sha256": document["evaluation"]["validation"]["record"]["sha256"],
        "validation_cohort_sha256": document["evaluation"]["validation"]["cohort"]["sha256"],
        "test_cohort": frozen["cohort"],
        "test_cohort_sha256": frozen["cohort"]["sha256"],
        "evaluation_protocol": frozen["evaluation_protocol"],
        "decision_policy": frozen["decision_policy"],
        "promotion_gates": frozen["promotion_gates"],
        "model_metadata_sha256": source["model_metadata"]["sha256"],
        "caches": source["caches"],
        "serving": document["serving"],
    }
    if freeze != expected_freeze:
        raise ArtifactValidationError("evaluation.frozen_test.freeze_record: freeze evidence is incomplete or differs from the manifest")

    return PromotedArtifact(manifest_path, document, evidence_paths, calibration)

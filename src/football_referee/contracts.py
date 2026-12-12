from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from .objectives import JOINT_LABELS


PREDICTION_SCHEMA_VERSION = "referevision.prediction/v2"
REVIEW_EXPORT_SCHEMA_VERSION = "referevision.review-export/v2"
OFFENCE_LABELS = ("No Offence", "Offence")
SANCTION_LABELS = ("No Card", "Yellow", "Red")
_HASH = re.compile(r"[0-9a-f]{64}")


class ContractValidationError(ValueError):
    pass


def _required_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractValidationError(f"{name} must be a non-empty string")


def _hash(value: str, name: str) -> None:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ContractValidationError(f"{name} must be a lowercase SHA256 digest")


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractValidationError(f"{name} must be numeric")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ContractValidationError(f"{name} must be finite and in [0, 1]")
    return float(value)


def _probabilities(value: dict[str, float], labels: tuple[str, ...] | list[str], name: str) -> None:
    if not isinstance(value, dict) or list(value) != list(labels):
        raise ContractValidationError(f"{name} labels and order must be {list(labels)!r}")
    for label, probability in value.items():
        _probability(probability, f"{name}.{label}")
    if not math.isclose(sum(value.values()), 1.0, abs_tol=1e-8, rel_tol=1e-8):
        raise ContractValidationError(f"{name} must sum to one")


def _joint_consistency(
    joint: dict[str, float],
    offence: dict[str, float],
    sanction: dict[str, float],
    name: str,
) -> None:
    _probabilities(joint, JOINT_LABELS, f"{name}.joint")
    _probabilities(offence, OFFENCE_LABELS, f"{name}.offence")
    _probabilities(sanction, SANCTION_LABELS, f"{name}.conditional_sanction")
    expected = [offence["No Offence"], *(offence["Offence"] * value for value in sanction.values())]
    for index, (label, probability) in enumerate(joint.items()):
        if not math.isclose(probability, expected[index], abs_tol=1e-8, rel_tol=1e-8):
            raise ContractValidationError(f"{name}.joint.{label} is incoherent with the component probabilities")


def _json_safe(value: Any) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ContractValidationError(f"Contract is not client-serializable JSON: {error}") from error


def _normalized_generalized_js(distributions: list[list[float]]) -> float | None:
    if len(distributions) < 2:
        return None
    count = len(distributions[0])
    mixture = [sum(row[index] for row in distributions) / len(distributions) for index in range(count)]

    def entropy(row: list[float]) -> float:
        return -sum(value * math.log(min(max(value, 1e-15), 1.0)) for value in row)

    divergence = (entropy(mixture) - sum(entropy(row) for row in distributions) / len(distributions)) / math.log(
        len(distributions)
    )
    return min(max(divergence, 0.0), 1.0)


def _close(actual: float | None, expected: float | None) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8)


@dataclass(frozen=True)
class PredictionWarning:
    code: str
    message: str

    def __post_init__(self) -> None:
        _required_text(self.code, "warning.code")
        _required_text(self.message, "warning.message")


@dataclass(frozen=True)
class ModelProvenance:
    artifact_kind: str
    deployment_status: str
    artifact_id: str | None
    model_version: str | None
    run_id: str
    checkpoint_name: str
    checkpoint_sha256: str
    portable_config_sha256: str
    resolved_config_sha256: str
    code_revision: str | None
    source_files_sha256: dict[str, str]
    execution_code_revision: str | None
    execution_source_files_sha256: dict[str, str]
    source_parity: str
    preprocessing_version: str
    backbone: dict
    calibration_version: str | None
    abstention_version: str | None

    def __post_init__(self) -> None:
        if self.artifact_kind not in {"experimental_boundary_run", "promoted_artifact"}:
            raise ContractValidationError("artifact_kind must distinguish experimental and promoted artifacts")
        expected_status = {
            "experimental_boundary_run": "experimental_not_promoted",
            "promoted_artifact": "promoted",
        }[self.artifact_kind]
        if self.deployment_status != expected_status:
            raise ContractValidationError("deployment_status is inconsistent with artifact_kind")
        for name in ("run_id", "checkpoint_name", "preprocessing_version"):
            _required_text(getattr(self, name), f"provenance.{name}")
        for name in ("checkpoint_sha256", "portable_config_sha256", "resolved_config_sha256"):
            _hash(getattr(self, name), f"provenance.{name}")
        for name in ("source_files_sha256", "execution_source_files_sha256"):
            hashes = getattr(self, name)
            if not isinstance(hashes, dict) or not hashes:
                raise ContractValidationError(f"provenance.{name} must be a non-empty mapping")
            for path, digest in hashes.items():
                _required_text(path, f"provenance.{name} key")
                _hash(digest, f"provenance.{name}.{path}")
        if self.source_parity not in {"exact", "different", "unavailable"}:
            raise ContractValidationError("source_parity must be exact, different, or unavailable")
        if self.artifact_kind == "experimental_boundary_run" and (
            self.artifact_id is not None
            or self.model_version is not None
            or self.calibration_version is not None
            or self.abstention_version is not None
        ):
            raise ContractValidationError("Experimental inference cannot claim promoted model, calibration, or abstention versions")
        if self.artifact_kind == "promoted_artifact":
            for name in ("artifact_id", "model_version", "calibration_version", "abstention_version"):
                _required_text(getattr(self, name), f"provenance.{name}")
        _json_safe(asdict(self))


@dataclass(frozen=True)
class ViewEvidence:
    view_id: str
    joint_probabilities: dict[str, float]
    offence_probabilities: dict[str, float]
    conditional_sanction_probabilities: dict[str, float]

    def __post_init__(self) -> None:
        _required_text(self.view_id, "view.view_id")
        _joint_consistency(
            self.joint_probabilities,
            self.offence_probabilities,
            self.conditional_sanction_probabilities,
            f"view[{self.view_id!r}]",
        )


@dataclass(frozen=True)
class ViewDisagreement:
    offence_normalized_generalized_js: float | None
    joint_normalized_generalized_js: float | None
    offence_probability_range: float
    emitted_joint_argmax_disagreement: bool

    def __post_init__(self) -> None:
        for name in ("offence_normalized_generalized_js", "joint_normalized_generalized_js"):
            value = getattr(self, name)
            if value is not None:
                _probability(value, f"disagreement.{name}")
        _probability(self.offence_probability_range, "disagreement.offence_probability_range")
        if not isinstance(self.emitted_joint_argmax_disagreement, bool):
            raise ContractValidationError("disagreement.emitted_joint_argmax_disagreement must be boolean")


@dataclass(frozen=True)
class StructuredPrediction:
    action_id: str
    request_id: str
    raw_argmax_label: str
    joint_probabilities: dict[str, float]
    offence_probabilities: dict[str, float]
    conditional_sanction_probabilities: dict[str, float]
    available_views: list[str]
    per_view: list[ViewEvidence]
    disagreement: ViewDisagreement
    warnings: list[PredictionWarning]
    provenance: ModelProvenance
    schema_version: str = PREDICTION_SCHEMA_VERSION
    outcome: str = "prediction"
    probability_status: str = "raw_uncalibrated"
    decision_label: str | None = None
    confidence: float | None = None
    abstention_reason: str | None = None
    input_source: str = "raw_clips"

    def __post_init__(self) -> None:
        if self.schema_version != PREDICTION_SCHEMA_VERSION:
            raise ContractValidationError(f"schema_version must be {PREDICTION_SCHEMA_VERSION!r}")
        _required_text(self.action_id, "action_id")
        _required_text(self.request_id, "request_id")
        if self.raw_argmax_label not in JOINT_LABELS:
            raise ContractValidationError("raw_argmax_label is not in the joint label map")
        _joint_consistency(
            self.joint_probabilities,
            self.offence_probabilities,
            self.conditional_sanction_probabilities,
            "prediction",
        )
        emitted_argmax = max(self.joint_probabilities, key=self.joint_probabilities.get)
        expected_confidence = self.joint_probabilities[emitted_argmax]
        if self.confidence is None or not _close(_probability(self.confidence, "confidence"), expected_confidence):
            raise ContractValidationError("confidence must equal the maximum emitted joint probability")
        if self.probability_status == "raw_uncalibrated":
            if self.outcome != "prediction" or self.raw_argmax_label != emitted_argmax:
                raise ContractValidationError("Raw predictions require a prediction outcome and raw joint argmax")
            if self.decision_label != self.raw_argmax_label or self.abstention_reason is not None:
                raise ContractValidationError("Raw predictions require a decision label and no abstention reason")
        elif self.probability_status == "temperature_scaled":
            if self.provenance.artifact_kind != "promoted_artifact":
                raise ContractValidationError("Calibrated probabilities require a promoted artifact")
            if self.outcome == "prediction":
                if self.decision_label != emitted_argmax or self.abstention_reason is not None:
                    raise ContractValidationError("A calibrated prediction must use the calibrated joint argmax")
            elif self.outcome == "abstention":
                if self.decision_label is not None or self.abstention_reason != "low_joint_confidence":
                    raise ContractValidationError("A confidence abstention requires no label and an explicit reason")
            else:
                raise ContractValidationError("Calibrated outcome must be prediction or abstention")
        else:
            raise ContractValidationError("Unsupported probability_status")
        if not self.available_views or len(set(self.available_views)) != len(self.available_views):
            raise ContractValidationError("available_views must contain unique view IDs")
        if [view.view_id for view in self.per_view] != self.available_views:
            raise ContractValidationError("per_view evidence must exactly match available_views and their order")
        if self.input_source not in {"raw_clips", "supplied_encoded_views"}:
            raise ContractValidationError("input_source must identify raw clips or supplied encoded views")
        has_unverified_warning = any(warning.code == "unverified_encoded_views" for warning in self.warnings)
        if (self.input_source == "supplied_encoded_views") != has_unverified_warning:
            raise ContractValidationError("Supplied encoded views require an explicit unverified-input warning")
        self._validate_disagreement()
        if self.probability_status == "raw_uncalibrated":
            if not any(warning.code == "raw_uncalibrated" for warning in self.warnings):
                raise ContractValidationError("Raw predictions require a raw_uncalibrated warning")
            if not any(warning.code == "abstention_not_applied" for warning in self.warnings):
                raise ContractValidationError("Raw predictions require an abstention_not_applied warning")
        _json_safe(self.to_dict())

    def _validate_disagreement(self) -> None:
        offence = [[view.offence_probabilities[label] for label in OFFENCE_LABELS] for view in self.per_view]
        joint = [[view.joint_probabilities[label] for label in JOINT_LABELS] for view in self.per_view]
        expected_range = max(row[1] for row in offence) - min(row[1] for row in offence)
        if not _close(self.disagreement.offence_probability_range, expected_range):
            raise ContractValidationError("disagreement.offence_probability_range differs from per-view evidence")
        expected_offence_js = _normalized_generalized_js(offence)
        expected_joint_js = _normalized_generalized_js(joint)
        if not _close(self.disagreement.offence_normalized_generalized_js, expected_offence_js):
            raise ContractValidationError("Offence JS disagreement differs from per-view evidence")
        if not _close(self.disagreement.joint_normalized_generalized_js, expected_joint_js):
            raise ContractValidationError("Joint JS disagreement differs from per-view evidence")
        argmaxes = [JOINT_LABELS[max(range(len(row)), key=lambda index: row[index])] for row in joint]
        expected_argmax_disagreement = len(joint) > 1 and any(label != argmaxes[0] for label in argmaxes)
        if self.disagreement.emitted_joint_argmax_disagreement != expected_argmax_disagreement:
            raise ContractValidationError("Cross-view joint argmax disagreement differs from per-view evidence")

    @classmethod
    def from_dict(cls, value: dict) -> StructuredPrediction:
        if not isinstance(value, dict):
            raise ContractValidationError("model_response must be an object")
        try:
            provenance = ModelProvenance(**value["provenance"])
            per_view = [ViewEvidence(**view) for view in value["per_view"]]
            prediction = cls(
                **{
                    **value,
                    "provenance": provenance,
                    "per_view": per_view,
                    "disagreement": ViewDisagreement(**value["disagreement"]),
                    "warnings": [PredictionWarning(**warning) for warning in value["warnings"]],
                }
            )
        except ContractValidationError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ContractValidationError(f"model_response is not a complete prediction: {error}") from error
        if prediction.to_dict() != value:
            raise ContractValidationError("model_response differs from its validated canonical representation")
        return prediction

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True)
class ReviewExport:
    action_id: str
    request_id: str
    reviewer_decision: str
    reviewer_rationale: str
    reviewed_at: str
    model_response: dict
    provenance: dict
    schema_version: str = REVIEW_EXPORT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != REVIEW_EXPORT_SCHEMA_VERSION:
            raise ContractValidationError(f"schema_version must be {REVIEW_EXPORT_SCHEMA_VERSION!r}")
        for name in ("action_id", "request_id", "reviewer_decision", "reviewer_rationale"):
            _required_text(getattr(self, name), name)
        try:
            timestamp = datetime.fromisoformat(self.reviewed_at.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as error:
            raise ContractValidationError("reviewed_at must be an ISO 8601 timestamp") from error
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ContractValidationError("reviewed_at must include a timezone")
        prediction = StructuredPrediction.from_dict(self.model_response)
        for name in ("action_id", "request_id"):
            if getattr(prediction, name) != getattr(self, name):
                raise ContractValidationError(f"{name} differs between review export and model response")
        if self.model_response["provenance"] != self.provenance:
            raise ContractValidationError("provenance must exactly match the complete model response")
        _json_safe(self.to_dict())

    @classmethod
    def from_prediction(
        cls,
        prediction: StructuredPrediction,
        reviewer_decision: str,
        reviewer_rationale: str,
        reviewed_at: str,
    ) -> ReviewExport:
        response = prediction.to_dict()
        return cls(
            action_id=prediction.action_id,
            request_id=prediction.request_id,
            reviewer_decision=reviewer_decision,
            reviewer_rationale=reviewer_rationale,
            reviewed_at=reviewed_at,
            model_response=response,
            provenance=deepcopy(response["provenance"]),
        )

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))

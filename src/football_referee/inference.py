from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Sequence

import numpy as np
import torch
import yaml
from transformers import VideoMAEModel

from .artifacts import (
    PromotedArtifact,
    load_promoted_artifact,
    validate_promoted_head_source,
    validate_serving_source,
)
from .boundary_model import BoundaryVARModel, load_boundary_checkpoint
from .boundary_training import (
    BoundaryCache,
    load_and_validate_cache_provenance,
    load_boundary_cache,
)
from .contracts import (
    JOINT_LABELS,
    ModelProvenance,
    PredictionWarning,
    StructuredPrediction,
    ViewDisagreement,
    ViewEvidence,
)
from .inference_support import encode_video_paths, verify_local_backbone
from .objectives import joint_probabilities_numpy
from .transforms import VideoTransform
from .view_analysis import normalized_generalized_js


@dataclass(frozen=True)
class RawClip:
    view_id: str
    path: str | Path


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_hashes_by_basename(source_record: dict) -> dict[str, str]:
    hashes = source_record.get("source_files_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Run source.json requires source_files_sha256")
    result = {}
    for name, digest in hashes.items():
        basename = Path(str(name)).name
        if basename in result and result[basename] != digest:
            raise ValueError(f"Run source provenance has ambiguous hashes for {basename}")
        result[basename] = str(digest)
    return result


def _execution_source_hashes() -> dict[str, str]:
    package_dir = Path(__file__).resolve().parent
    return {
        name: _sha256(package_dir / name)
        for name in (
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
    }


def _source_parity(training_hashes: dict[str, str], execution_hashes: dict[str, str]) -> str:
    required = {"boundary_model.py", "features.py", "objectives.py", "transforms.py", "video.py"}
    if any(name not in training_hashes for name in required):
        return "unavailable"
    return "exact" if all(training_hashes[name] == execution_hashes[name] for name in required) else "different"


def _public_backbone(backbone: dict) -> dict:
    result = dict(backbone)
    name = str(result.get("name", ""))
    if result.get("local_sha256") is not None or Path(name).expanduser().exists():
        result["name"] = "local_content_hashed_backbone"
    result.pop("local_files", None)
    return result


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    shifted = np.exp(values - values.max(axis=-1, keepdims=True))
    return shifted / shifted.sum(axis=-1, keepdims=True)


def _distribution(values: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    return {label: float(value) for label, value in zip(labels, values, strict=True)}


@dataclass
class ExperimentalBoundaryRun:
    run_dir: Path
    checkpoint_path: Path
    model: BoundaryVARModel
    metadata: dict
    run_record: dict
    resolved_config: dict
    source_record: dict
    validation_cache: BoundaryCache
    checkpoint_sha256: str
    resolved_config_sha256: str
    transform_settings: dict
    backbone: dict
    warnings: tuple[PredictionWarning, ...]

    @classmethod
    def load(
        cls,
        run_dir: str | Path,
        checkpoint: str,
        validation_cache: str | Path,
    ) -> ExperimentalBoundaryRun:
        run_path = Path(run_dir).expanduser().resolve()
        if not run_path.is_dir():
            raise FileNotFoundError(f"Explicit BoundaryVAR run directory does not exist: {run_path}")
        if (
            not isinstance(checkpoint, str)
            or not checkpoint
            or checkpoint in {".", ".."}
            or "/" in checkpoint
            or "\\" in checkpoint
            or not checkpoint.endswith(".safetensors")
        ):
            raise ValueError("checkpoint must be an explicit .safetensors file name within run_dir")
        checkpoint_path = run_path / checkpoint
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Explicit BoundaryVAR checkpoint does not exist: {checkpoint_path}")

        run_record = _read_json(run_path / "run.json")
        metadata = _read_json(run_path / "model_metadata.json")
        source_record = _read_json(run_path / "source.json")
        if run_record.get("run_id") != run_path.name:
            raise ValueError("run.json run_id must match the explicit run directory name")
        if run_record.get("best_checkpoint_restored") is not True or run_record.get("best_epoch") is None:
            raise ValueError("Only completed runs with a restored selected checkpoint are supported")
        if checkpoint not in {run_record.get("best_checkpoint"), run_record.get("final_checkpoint")}:
            raise ValueError("checkpoint must be the explicit best or final checkpoint recorded by run.json")
        if metadata.get("architecture") != "BoundaryVARModel" or metadata.get("format_version") != 1:
            raise ValueError("Unsupported BoundaryVAR model metadata")
        if metadata.get("joint_classes") != JOINT_LABELS:
            raise ValueError("Checkpoint joint label map differs from the package label map")

        resolved_config_path = run_path / "resolved_config.yaml"
        with resolved_config_path.open(encoding="utf-8") as handle:
            resolved_config = yaml.safe_load(handle)
        if not isinstance(resolved_config, dict):
            raise ValueError("resolved_config.yaml must contain a mapping")
        for name in ("input_dim", "hidden_dim", "dropout", "pooling"):
            if resolved_config.get("model", {}).get(name) != metadata.get(name):
                raise ValueError(f"Resolved config and model metadata differ for model.{name}")

        cache = load_boundary_cache(validation_cache)
        load_and_validate_cache_provenance(cache, "validation")
        if not cache.provenance_complete:
            raise ValueError(
                f"Raw inference requires complete validation-cache provenance; missing {cache.provenance_missing_fields}"
            )
        cache_record = run_record.get("caches", {}).get("validation", {})
        if not cache_record.get("sha256") or cache.sha256 != cache_record["sha256"]:
            raise ValueError("Validation cache SHA256 differs from the explicit training run")
        sidecar_record = cache_record.get("sidecar")
        if (
            not isinstance(sidecar_record, dict)
            or sidecar_record.get("sha256") != cache.provenance_sha256
            or Path(str(sidecar_record.get("path", ""))).name != cache.provenance_path.name
        ):
            raise ValueError("Validation cache sidecar SHA256 differs from the explicit training run")
        if cache_record.get("cache_id") != str(cache["cache_id"].reshape(-1)[0]):
            raise ValueError("Validation cache ID differs from the explicit training run")
        source_cache_record = source_record.get("validation_cache", {})
        if (
            source_cache_record.get("sha256") != cache.sha256
            or source_cache_record.get("sidecar", {}).get("sha256") != cache.provenance_sha256
        ):
            raise ValueError("Validation cache or sidecar differs from source.json")
        if cache["embeddings"].shape[-1] != int(metadata["input_dim"]):
            raise ValueError("Validation cache embedding dimension differs from model.input_dim")

        provenance = cache.provenance or {}
        identity = provenance.get("cache_identity", {})
        transform_settings = identity.get("transform")
        backbone = identity.get("backbone")
        if not isinstance(transform_settings, dict) or transform_settings.get("class") != "VideoTransform":
            raise ValueError("Validation cache lacks VideoTransform preprocessing identity")
        if transform_settings.get("is_train") is not False:
            raise ValueError("Raw inference requires evaluation transforms")
        if transform_settings.get("mean") != VideoTransform.MEAN or transform_settings.get("std") != VideoTransform.STD:
            raise ValueError("Raw inference requires the exact VideoTransform normalization constants")
        if provenance.get("transform") != transform_settings:
            raise ValueError("Validation cache transform differs between its identity and sidecar")
        if not isinstance(backbone, dict) or not backbone.get("name"):
            raise ValueError("Validation cache lacks backbone identity")
        if backbone.get("frozen") is False:
            raise ValueError("BoundaryVAR raw inference requires the frozen backbone contract")
        resolved_revision = backbone.get("resolved_revision")
        if resolved_revision is None and backbone.get("local_sha256") is None:
            raise ValueError("Backbone identity must contain a resolved revision or local content hash")
        if resolved_revision is not None and (
            not isinstance(resolved_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", resolved_revision)
        ):
            raise ValueError("Backbone resolved_revision must be a full lowercase commit hash")
        if int(cache.provenance.get("backbone", {}).get("hidden_size", -1)) != int(metadata["input_dim"]):
            raise ValueError("Pinned backbone hidden size differs from model.input_dim")
        sidecar_backbone = cache.provenance.get("backbone", {})
        if any(sidecar_backbone.get(name) != backbone.get(name) for name in backbone):
            raise ValueError("Backbone identity differs between cache identity and sidecar")
        if (
            cache.provenance.get("shapes", {}).get("embeddings") != list(cache["embeddings"].shape)
            or cache.provenance.get("counts", {}).get("max_views") != int(cache["view_mask"].shape[1])
            or cache.provenance.get("counts", {}).get("valid_views") != int(cache["view_mask"].sum())
        ):
            raise ValueError("Validation cache sidecar shapes or view counts differ from the NPZ")
        package_dir = Path(__file__).resolve().parent
        extraction_hashes = cache.extraction_compatibility.get("extraction_code_hashes") or {}
        for name in ("transforms.py", "video.py"):
            expected = extraction_hashes.get(name)
            if not expected or _sha256(package_dir / name) != expected:
                raise ValueError(f"Current {name} differs from the validation cache extraction implementation")

        source_hashes = _source_hashes_by_basename(source_record)
        execution_hashes = _execution_source_hashes()
        parity = _source_parity(source_hashes, execution_hashes)
        warnings = [
            PredictionWarning(
                "experimental_not_promoted",
                "This is explicit-run research inference, not a promoted deployment artifact.",
            )
        ]
        if run_record.get("smoke") or run_record.get("pipeline_validation_only") or cache.smoke_cache:
            warnings.append(
                PredictionWarning("pipeline_validation_only", "The run or validation cache is smoke/partial evidence.")
            )
        for name in ("boundary_model.py", "features.py", "objectives.py"):
            if source_hashes.get(name) and source_hashes[name] != execution_hashes[name]:
                warnings.append(
                    PredictionWarning(
                        "training_execution_source_mismatch",
                        f"Training and execution hashes differ for {name}; exact numerical parity is not claimed.",
                    )
                )

        model = BoundaryVARModel(
            input_dim=int(metadata["input_dim"]),
            hidden_dim=int(metadata["hidden_dim"]),
            dropout=float(metadata["dropout"]),
            pooling=str(metadata["pooling"]),
        )
        load_boundary_checkpoint(model, checkpoint_path)
        model.requires_grad_(False)
        model.eval()
        return cls(
            run_dir=run_path,
            checkpoint_path=checkpoint_path,
            model=model,
            metadata=metadata,
            run_record=run_record,
            resolved_config=resolved_config,
            source_record=source_record,
            validation_cache=cache,
            checkpoint_sha256=_sha256(checkpoint_path),
            resolved_config_sha256=_sha256(resolved_config_path),
            transform_settings=dict(transform_settings),
            backbone=dict(backbone),
            warnings=tuple(warnings),
        )

    @property
    def max_views(self) -> int:
        return int(self.validation_cache["view_mask"].shape[1])

    def public_provenance(self) -> ModelProvenance:
        source = self.run_record.get("source", {})
        config_hash = source.get("config_sha256")
        if not config_hash:
            raise ValueError("Run source provenance lacks portable source config SHA256")
        training_hashes = _source_hashes_by_basename(self.source_record)
        execution_hashes = _execution_source_hashes()
        return ModelProvenance(
            artifact_kind="experimental_boundary_run",
            deployment_status="experimental_not_promoted",
            artifact_id=None,
            model_version=None,
            run_id=str(self.run_record["run_id"]),
            checkpoint_name=self.checkpoint_path.name,
            checkpoint_sha256=self.checkpoint_sha256,
            portable_config_sha256=str(config_hash),
            resolved_config_sha256=self.resolved_config_sha256,
            code_revision=source.get("code_revision"),
            source_files_sha256=dict(self.source_record["source_files_sha256"]),
            execution_code_revision=None,
            execution_source_files_sha256=execution_hashes,
            source_parity=_source_parity(training_hashes, execution_hashes),
            preprocessing_version=f"VideoTransform/cache-schema-{self.validation_cache.provenance['cache_schema_version']}",
            backbone=_public_backbone(self.backbone),
            calibration_version=None,
            abstention_version=None,
        )


class _BoundaryVARInference:
    model: BoundaryVARModel
    metadata: dict
    transform_settings: dict
    backbone_identity: dict
    calibration_parameters: dict | None = None
    abstention: dict | None = None

    def _initialize_runtime(
        self,
        device: str | torch.device,
        view_chunk_size: int,
        local_backbone_only: bool,
    ) -> None:
        if isinstance(view_chunk_size, bool) or not isinstance(view_chunk_size, int) or view_chunk_size < 1:
            raise ValueError("view_chunk_size must be a positive integer")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        self.view_chunk_size = view_chunk_size
        self.local_backbone_only = bool(local_backbone_only)
        self.model.to(self.device)
        self.model.eval()
        self._backbone: VideoMAEModel | None = None
        self._transform = VideoTransform({"video": self.transform_settings}, is_train=False)

    def _load_backbone(self) -> VideoMAEModel:
        identity = self.backbone_identity
        verify_local_backbone(identity)
        revision = identity.get("resolved_revision")
        if identity.get("local_sha256") is None and revision is None:
            raise ValueError("Remote backbone requires an exact resolved commit; requested aliases are insufficient")
        kwargs = {"local_files_only": self.local_backbone_only}
        if revision is not None:
            kwargs["revision"] = revision
        backbone = VideoMAEModel.from_pretrained(identity["name"], **kwargs)
        if int(backbone.config.hidden_size) != int(self.metadata["input_dim"]):
            raise ValueError("Loaded backbone hidden size differs from checkpoint input_dim")
        if identity.get("local_sha256") is not None:
            actual_commit = getattr(backbone.config, "_commit_hash", None)
            if actual_commit is not None and revision is not None and actual_commit != revision:
                raise ValueError("Loaded backbone commit differs from the artifact identity")
        backbone.requires_grad_(False)
        backbone.eval()
        backbone.to(self.device)
        return backbone

    @property
    def backbone(self) -> VideoMAEModel:
        if self._backbone is None:
            self._backbone = self._load_backbone()
        return self._backbone

    def _encode(self, clips: Sequence[RawClip]) -> torch.Tensor:
        return encode_video_paths(
            [clip.path for clip in clips],
            self.backbone,
            self._transform,
            int(self.transform_settings["num_frames"]),
            self.device,
            self.view_chunk_size,
        )

    def _validate_views(self, view_ids: Sequence[str]) -> list[str]:
        ids = list(view_ids)
        if not ids or len(ids) > self.max_views or len(set(ids)) != len(ids):
            raise ValueError(f"view_ids must contain 1..{self.max_views} unique views")
        if any(not isinstance(view_id, str) or not view_id.strip() for view_id in ids):
            raise ValueError("Every view requires a non-empty view_id")
        return ids

    def predict(
        self,
        action_id: str,
        request_id: str,
        views: Sequence[RawClip],
    ) -> StructuredPrediction:
        clips = list(views)
        if not clips:
            raise ValueError("At least one raw clip view is required")
        ids = self._validate_views([clip.view_id for clip in clips])
        embeddings = self._encode(clips)
        return self._predict_encoded(action_id, request_id, ids, embeddings, "raw_clips")

    def predict_encoded_views(
        self,
        action_id: str,
        request_id: str,
        view_ids: Sequence[str],
        embeddings: torch.Tensor | np.ndarray,
    ) -> StructuredPrediction:
        ids = self._validate_views(view_ids)
        return self._predict_encoded(action_id, request_id, ids, embeddings, "supplied_encoded_views")

    def _predict_encoded(
        self,
        action_id: str,
        request_id: str,
        ids: list[str],
        embeddings: torch.Tensor | np.ndarray,
        input_source: str,
    ) -> StructuredPrediction:
        tensor = torch.as_tensor(embeddings, dtype=torch.float32, device=self.device)
        expected = (len(ids), int(self.metadata["input_dim"]))
        if tensor.shape != expected:
            raise ValueError(f"embeddings must have shape {expected}")
        if not torch.isfinite(tensor).all():
            raise ValueError("embeddings must be finite")
        batched = tensor.unsqueeze(0)
        view_mask = torch.ones((1, len(ids)), dtype=torch.bool, device=self.device)
        self.model.eval()
        with torch.inference_mode():
            output = self.model(batched, view_mask)
            offence_logits = output.offence_logits[0].cpu().numpy().astype(np.float64)
            sanction_logits = output.sanction_logits[0].cpu().numpy().astype(np.float64)
            per_view_offence_logits = output.per_view_offence_logits[0].cpu().numpy().astype(np.float64)
            per_view_sanction_logits = output.per_view_sanction_logits[0].cpu().numpy().astype(np.float64)

        raw_joint_array = joint_probabilities_numpy(offence_logits, sanction_logits)
        raw_argmax_label = JOINT_LABELS[int(raw_joint_array.argmax())]
        if self.calibration_parameters is not None:
            offence_logits = offence_logits / float(self.calibration_parameters["offence_temperature"])
            sanction_logits = sanction_logits / float(self.calibration_parameters["sanction_temperature"])
            per_view_offence_logits = per_view_offence_logits / float(
                self.calibration_parameters["offence_temperature"]
            )
            per_view_sanction_logits = per_view_sanction_logits / float(
                self.calibration_parameters["sanction_temperature"]
            )

        joint_array = joint_probabilities_numpy(offence_logits, sanction_logits)
        per_view_joint_array = joint_probabilities_numpy(per_view_offence_logits, per_view_sanction_logits)
        offence_array = _softmax(offence_logits)
        sanction_array = _softmax(sanction_logits)
        per_view_offence_array = _softmax(per_view_offence_logits)
        per_view_sanction_array = _softmax(per_view_sanction_logits)

        per_view = [
            ViewEvidence(
                view_id=view_id,
                joint_probabilities=_distribution(per_view_joint_array[index], JOINT_LABELS),
                offence_probabilities=_distribution(per_view_offence_array[index], JOINT_LABELS[:1] + ["Offence"]),
                conditional_sanction_probabilities=_distribution(
                    per_view_sanction_array[index], ["No Card", "Yellow", "Red"]
                ),
            )
            for index, view_id in enumerate(ids)
        ]
        joint_argmax = per_view_joint_array.argmax(axis=1)
        disagreement = ViewDisagreement(
            offence_normalized_generalized_js=normalized_generalized_js(per_view_offence_array),
            joint_normalized_generalized_js=normalized_generalized_js(per_view_joint_array),
            offence_probability_range=float(
                per_view_offence_array[:, 1].max() - per_view_offence_array[:, 1].min()
            ),
            emitted_joint_argmax_disagreement=bool(len(ids) > 1 and np.any(joint_argmax != joint_argmax[0])),
        )
        warnings = list(self.base_warnings)
        if input_source == "supplied_encoded_views":
            warnings.append(
                PredictionWarning(
                    "unverified_encoded_views",
                    "Supplied embeddings are model inputs only; raw extraction, backbone identity, and preprocessing were not verified for them.",
                )
            )
        confidence = float(joint_array.max())
        decision_label = JOINT_LABELS[int(joint_array.argmax())]
        outcome = "prediction"
        abstention_reason = None
        probability_status = "raw_uncalibrated"
        if self.calibration_parameters is None:
            decision_label = raw_argmax_label
            warnings.extend(
                [
                    PredictionWarning(
                        "raw_uncalibrated",
                        "All probabilities and the raw argmax are uncalibrated; no calibrated confidence is claimed.",
                    ),
                    PredictionWarning(
                        "abstention_not_applied",
                        "No abstention threshold was applied; the raw output requires human review.",
                    ),
                ]
            )
        else:
            probability_status = "temperature_scaled"
            if confidence < float(self.abstention["thresholds"]["min_joint_confidence"]):
                outcome = "abstention"
                decision_label = None
                abstention_reason = "low_joint_confidence"
        return StructuredPrediction(
            action_id=action_id,
            request_id=request_id,
            raw_argmax_label=raw_argmax_label,
            joint_probabilities=_distribution(joint_array, JOINT_LABELS),
            offence_probabilities=_distribution(offence_array, ["No Offence", "Offence"]),
            conditional_sanction_probabilities=_distribution(sanction_array, ["No Card", "Yellow", "Red"]),
            available_views=ids,
            per_view=per_view,
            disagreement=disagreement,
            warnings=warnings,
            provenance=self.public_provenance(),
            outcome=outcome,
            probability_status=probability_status,
            decision_label=decision_label,
            confidence=confidence,
            abstention_reason=abstention_reason,
            input_source=input_source,
        )


class RawClipBoundaryVARInference(_BoundaryVARInference):
    def __init__(
        self,
        run: ExperimentalBoundaryRun,
        device: str | torch.device = "cpu",
        view_chunk_size: int = 1,
        local_backbone_only: bool = True,
    ) -> None:
        self.run = run
        self.model = run.model
        self.metadata = run.metadata
        self.transform_settings = run.transform_settings
        self.backbone_identity = run.backbone
        self.calibration_parameters = None
        self.abstention = None
        self.base_warnings = list(run.warnings)
        self._initialize_runtime(device, view_chunk_size, local_backbone_only)

    @property
    def max_views(self) -> int:
        return self.run.max_views

    def public_provenance(self) -> ModelProvenance:
        return self.run.public_provenance()

    @classmethod
    def from_run(
        cls,
        run_dir: str | Path,
        checkpoint: str,
        validation_cache: str | Path,
        **kwargs,
    ) -> RawClipBoundaryVARInference:
        return cls(ExperimentalBoundaryRun.load(run_dir, checkpoint, validation_cache), **kwargs)


class PromotedBoundaryVARInference(_BoundaryVARInference):
    def __init__(
        self,
        artifact: PromotedArtifact,
        device: str | torch.device = "cpu",
        view_chunk_size: int = 1,
        local_backbone_only: bool = True,
    ) -> None:
        self.artifact = artifact
        document = artifact.document
        model_spec = document["model"]
        self.metadata = dict(model_spec)
        self.model = BoundaryVARModel(
            input_dim=int(model_spec["input_dim"]),
            hidden_dim=int(model_spec["hidden_dim"]),
            dropout=float(model_spec["dropout"]),
            pooling=str(model_spec["pooling"]),
        )
        load_boundary_checkpoint(self.model, artifact.checkpoint_path)
        self.model.requires_grad_(False)
        self.model.eval()
        self.transform_settings = dict(document["preprocessing"]["transform"])
        self.backbone_identity = dict(document["backbone"])
        self.calibration_parameters = dict(artifact.calibration_parameters)
        self.abstention = dict(document["abstention"])
        self.base_warnings = []
        validate_serving_source(document["serving"])
        validate_promoted_head_source(document)
        self._initialize_runtime(device, view_chunk_size, local_backbone_only)

    @property
    def max_views(self) -> int:
        return int(self.artifact.document["available_view_policy"]["max_views"])

    @property
    def min_views(self) -> int:
        return int(self.artifact.document["available_view_policy"]["min_views"])

    def _validate_views(self, view_ids: Sequence[str]) -> list[str]:
        ids = super()._validate_views(view_ids)
        if len(ids) < self.min_views:
            raise ValueError(f"This promoted artifact requires at least {self.min_views} views")
        return ids

    def public_provenance(self) -> ModelProvenance:
        document = self.artifact.document
        source = document["source"]
        training_hashes = _source_hashes_by_basename(source)
        execution_hashes = _execution_source_hashes()
        return ModelProvenance(
            artifact_kind="promoted_artifact",
            deployment_status="promoted",
            artifact_id=document["artifact_id"],
            model_version=document["model_version"],
            run_id=source["run"]["run_id"],
            checkpoint_name=PurePosixPath(source["checkpoint"]["path"]).name,
            checkpoint_sha256=source["checkpoint"]["sha256"],
            portable_config_sha256=source["portable_config"]["sha256"],
            resolved_config_sha256=source["resolved_config"]["sha256"],
            code_revision=source["code_revision"],
            source_files_sha256=dict(source["source_files_sha256"]),
            execution_code_revision=None,
            execution_source_files_sha256=execution_hashes,
            source_parity=_source_parity(training_hashes, execution_hashes),
            preprocessing_version=document["preprocessing"]["version"],
            backbone=_public_backbone(document["backbone"]),
            calibration_version=document["calibration"]["version"],
            abstention_version=document["abstention"]["version"],
        )

    @classmethod
    def from_artifact(
        cls,
        manifest_path: str | Path,
        **kwargs,
    ) -> PromotedBoundaryVARInference:
        return cls(load_promoted_artifact(manifest_path), **kwargs)

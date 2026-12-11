from __future__ import annotations

import csv
import hashlib
import json
import math
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from safetensors.torch import load_file

from .boundary_model import BoundaryVARModel, load_boundary_checkpoint, save_boundary_checkpoint
from .objectives import (
    JOINT_LABELS,
    candidate_set_nll,
    candidate_set_offence_component_nll,
    joint_cross_entropy,
    joint_offence_component_cross_entropy,
    joint_probabilities_numpy,
    soft_target_cross_entropy,
    soft_target_offence_component_cross_entropy,
)
from .runtime import environment_info, new_run_id, set_reproducibility, source_provenance, write_json


METHODS = ("candidate", "soft", "hard", "clean_only")
PRIMARY_COHORT = "severity_2"
COHORTS = ("clean", "severity_2", "severity_4", "between")
HISTORICAL_LABELS = ["No Offence", "Offence - No Card", "Offence - Card"]
SANCTION_LABELS = ["No Card", "Yellow", "Red"]


@dataclass
class BoundaryCache:
    path: Path
    sha256: str
    arrays: dict[str, np.ndarray]
    provenance_path: Path | None = None
    provenance_sha256: str | None = None
    provenance: dict | None = None
    provenance_complete: bool = False
    provenance_missing_fields: list[str] = field(default_factory=list)
    smoke_cache: bool = False
    extraction_compatibility: dict = field(default_factory=dict)

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]

    def __len__(self) -> int:
        return int(self.arrays["action_ids"].shape[0])


@dataclass
class MethodTargets:
    supervision_mask: np.ndarray
    candidate_mask: np.ndarray
    soft_targets: np.ndarray
    hard_labels: np.ndarray


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _initial_parameter_sha256(model: BoundaryVARModel) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        tensor = parameter.detach().cpu().contiguous()
        array = tensor.numpy()
        if array.dtype.byteorder == ">":
            array = array.byteswap().view(array.dtype.newbyteorder("<"))
        descriptor = json.dumps(
            {"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)},
            separators=(",", ":"),
        ).encode("utf-8")
        values = array.tobytes(order="C")
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values)
    return digest.hexdigest()


def _update_batch_order_digest(
    digest,
    epoch: int,
    batch: int,
    action_ids: np.ndarray,
) -> None:
    payload = json.dumps(
        {
            "epoch": epoch,
            "batch": batch,
            "action_ids": _string_values(action_ids),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


def _string_values(values: np.ndarray) -> list[str]:
    return [str(value) for value in values.tolist()]


def _cohort_names(cache: BoundaryCache) -> list[str]:
    return _string_values(cache["cohort_names"])


def _cohort_mask(cache: BoundaryCache, name: str) -> np.ndarray:
    names = _cohort_names(cache)
    if name not in names:
        return np.zeros(len(cache), dtype=np.bool_)
    code = names.index(name)
    return cache["cohort_codes"] == code


def _validate_cache(arrays: dict[str, np.ndarray], path: Path) -> None:
    required = {
        "embeddings",
        "view_mask",
        "action_ids",
        "view_ids",
        "match_ids",
        "joint_candidate_mask",
        "supervision_mask",
        "joint_labels",
        "historical_labels",
        "cohort_codes",
        "cohort_names",
        "cache_id",
    }
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f"Cache {path} is missing required arrays: {sorted(missing)}")
    embeddings = arrays["embeddings"]
    if embeddings.ndim != 3 or embeddings.shape[0] < 1 or embeddings.shape[1] < 1 or embeddings.shape[2] < 1:
        raise ValueError(f"Cache {path} embeddings must have non-empty shape [N, V, D]")
    if not np.issubdtype(embeddings.dtype, np.floating):
        raise TypeError(f"Cache {path} embeddings must have a floating-point dtype")
    n_actions, n_views, _ = embeddings.shape
    expected = {
        "view_mask": (n_actions, n_views),
        "action_ids": (n_actions,),
        "view_ids": (n_actions, n_views),
        "match_ids": (n_actions,),
        "joint_candidate_mask": (n_actions, len(JOINT_LABELS)),
        "supervision_mask": (n_actions,),
        "joint_labels": (n_actions,),
        "historical_labels": (n_actions,),
        "cohort_codes": (n_actions,),
    }
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"Cache {path} array {name} must have shape {shape}, got {arrays[name].shape}")
    if arrays["cohort_names"].ndim != 1 or arrays["cohort_names"].size < 1:
        raise ValueError(f"Cache {path} cohort_names must be a non-empty vector")
    if arrays["cache_id"].ndim > 1 or arrays["cache_id"].size != 1:
        raise ValueError(f"Cache {path} cache_id must be scalar")
    if not np.issubdtype(arrays["cohort_codes"].dtype, np.integer):
        raise TypeError(f"Cache {path} cohort_codes must have an integer dtype")
    for name in ("joint_labels", "historical_labels"):
        if not np.issubdtype(arrays[name].dtype, np.integer):
            raise TypeError(f"Cache {path} {name} must have an integer dtype")
    names = _string_values(arrays["cohort_names"])
    if len(set(names)) != len(names):
        raise ValueError(f"Cache {path} cohort_names must be unique")
    unknown = set(names) - set(COHORTS)
    if unknown:
        raise ValueError(f"Cache {path} contains unsupported cohorts: {sorted(unknown)}")
    codes = arrays["cohort_codes"]
    if ((codes < 0) | (codes >= len(names))).any():
        raise ValueError(f"Cache {path} cohort_codes are out of range")
    if arrays["view_mask"].dtype != np.bool_ or arrays["joint_candidate_mask"].dtype != np.bool_:
        raise TypeError(f"Cache {path} view_mask and joint_candidate_mask must be boolean")
    if arrays["supervision_mask"].dtype != np.bool_:
        raise TypeError(f"Cache {path} supervision_mask must be boolean")
    if not arrays["view_mask"].any(axis=1).all():
        raise ValueError(f"Cache {path} contains actions without a valid view")
    if not np.isfinite(embeddings[arrays["view_mask"]]).all():
        raise ValueError(f"Cache {path} contains non-finite valid-view embeddings")
    action_ids = _string_values(arrays["action_ids"])
    match_ids = _string_values(arrays["match_ids"])
    if any(not value for value in action_ids + match_ids):
        raise ValueError(f"Cache {path} action_ids and match_ids must be non-empty")
    if len(set(action_ids)) != len(action_ids):
        raise ValueError(f"Cache {path} contains duplicate action_ids")
    if not str(arrays["cache_id"].reshape(-1)[0]):
        raise ValueError(f"Cache {path} cache_id must be non-empty")


def load_boundary_cache(path: str | Path, limit: int | None = None) -> BoundaryCache:
    cache_path = Path(path).expanduser().resolve()
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided")
    if not cache_path.is_file():
        raise FileNotFoundError(f"Feature cache does not exist: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    _validate_cache(arrays, cache_path)
    if limit is not None:
        arrays = {
            name: value if name in {"cohort_names", "cache_id"} else value[:limit].copy()
            for name, value in arrays.items()
        }
        _validate_cache(arrays, cache_path)
    return BoundaryCache(cache_path, _sha256(cache_path), arrays)


def _first_present(containers: tuple[dict, ...], names: tuple[str, ...]):
    for container in containers:
        for name in names:
            if name in container and container[name] is not None:
                return container[name]
    return None


def _extraction_code_hashes(identity: dict, provenance: dict) -> dict | None:
    names = ("source_files_sha256", "extraction_code_hashes", "extraction_source_sha256", "code_hashes")
    value = _first_present((identity, provenance), names)
    if value is None:
        for container in (
            identity.get("extraction_code"),
            provenance.get("extraction_code"),
            identity.get("extraction"),
            identity.get("source"),
        ):
            if isinstance(container, dict):
                value = _first_present((container,), names + ("source_sha256", "files_sha256"))
                if value is not None:
                    break
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("Cache extraction code hashes must be a non-empty mapping")
    return value


def _runtime_versions(identity: dict, provenance: dict) -> dict | None:
    value = _first_present((identity, provenance), ("runtime_versions", "runtime", "environment"))
    if value is None:
        for container in (identity.get("extraction_code"), provenance.get("extraction_code"), identity.get("extraction")):
            if isinstance(container, dict):
                value = _first_present((container,), ("runtime_versions", "runtime", "environment"))
                if value is not None:
                    break
    if value is None:
        return None
    if not isinstance(value, dict) or not value:
        raise ValueError("Cache runtime versions must be a non-empty mapping")
    if "packages" not in value and not ({"captured_at", "executable", "platform"} & value.keys()):
        return value
    relevant_packages = ("torch", "torchvision", "transformers", "numpy", "opencv-python-headless")
    packages = value.get("packages") or {}
    return {
        "python": value.get("python", value.get("python_version")),
        "packages": {name: packages.get(name) for name in relevant_packages},
    }


def _resolved_backbone(identity: dict, provenance: dict):
    backbone = identity["backbone"]
    if not isinstance(backbone, dict):
        raise ValueError("cache_identity.backbone must be a mapping")
    resolved = identity.get("resolved_backbone")
    if resolved is None:
        for name, value in backbone.items():
            if name.startswith("resolved") or name in {"commit_hash", "resolved_commit", "local_sha256"}:
                if value is not None:
                    resolved = {name: value}
                    break
    if resolved is None:
        provenance_backbone = provenance.get("backbone")
        if isinstance(provenance_backbone, dict):
            resolved = _first_present((provenance_backbone,), ("resolved_revision", "revision", "local_sha256"))
    return resolved


def load_and_validate_cache_provenance(cache: BoundaryCache, expected_split: str) -> BoundaryCache:
    provenance_path = cache.path.with_suffix(".provenance.json")
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Required cache provenance sidecar does not exist: {provenance_path}")
    try:
        with provenance_path.open(encoding="utf-8") as handle:
            provenance = json.load(handle)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid cache provenance JSON at {provenance_path}: {error}") from error
    if not isinstance(provenance, dict):
        raise ValueError(f"Cache provenance must be a JSON object: {provenance_path}")
    if provenance.get("split") != expected_split:
        raise ValueError(
            f"Cache {cache.path} must have provenance split {expected_split!r}, got {provenance.get('split')!r}"
        )
    identity = provenance.get("cache_identity")
    if not isinstance(identity, dict):
        raise ValueError(f"Cache provenance {provenance_path} requires a cache_identity mapping")
    if identity.get("split") != expected_split:
        raise ValueError(
            f"Cache identity for {cache.path} must have split {expected_split!r}, got {identity.get('split')!r}"
        )
    cache_file = provenance.get("cache_file")
    if cache_file is not None and cache_file != cache.path.name:
        raise ValueError(f"Cache provenance file name mismatch for {cache.path}: {cache_file!r}")
    for name in ("partial", "smoke_cache"):
        if name in provenance and not isinstance(provenance[name], bool):
            raise ValueError(f"Cache provenance field {name} must be boolean")
    for name in ("data_root", "backbone", "transform"):
        if name not in identity or identity[name] is None:
            raise ValueError(f"Cache provenance {provenance_path} is missing cache_identity.{name}")

    cache_id = str(cache["cache_id"].reshape(-1)[0])
    sidecar_cache_id = _first_present((provenance,), ("cache_sha256", "cache_id"))
    if sidecar_cache_id is not None and str(sidecar_cache_id) != cache_id:
        raise ValueError(
            f"Cache ID mismatch for {cache.path}: array contains {cache_id!r}, sidecar contains {sidecar_cache_id!r}"
        )
    code_hashes = _extraction_code_hashes(identity, provenance)
    runtime_versions = _runtime_versions(identity, provenance)
    resolved_backbone = _resolved_backbone(identity, provenance)
    missing = []
    required_values = {
        "cache_file": cache_file,
        "cache_sha256": sidecar_cache_id,
        "cache_identity.schema_version": identity.get("schema_version"),
        "cache_identity.manifest_sha256": identity.get("manifest_sha256"),
        "resolved_backbone": resolved_backbone,
        "extraction_code_hashes": code_hashes,
        "runtime_versions": runtime_versions,
    }
    for name, value in required_values.items():
        if value is None or value == "":
            missing.append(name)
    for name in ("limit", "partial", "smoke_cache"):
        if name not in provenance:
            missing.append(name)

    compatibility = {
        "data_root": identity["data_root"],
        "backbone": deepcopy(identity["backbone"]),
        "resolved_backbone": deepcopy(resolved_backbone),
        "transform": deepcopy(identity["transform"]),
        "extraction_code_hashes": deepcopy(code_hashes),
        "runtime_versions": deepcopy(runtime_versions),
    }
    partial = bool(
        provenance.get("partial", False)
        or provenance.get("smoke_cache", False)
        or provenance.get("limit") is not None
        or identity.get("limit") is not None
    )
    cache.provenance_path = provenance_path
    cache.provenance_sha256 = _sha256(provenance_path)
    cache.provenance = provenance
    cache.provenance_missing_fields = missing
    cache.provenance_complete = not missing
    cache.smoke_cache = partial or not cache.provenance_complete
    cache.extraction_compatibility = compatibility
    return cache


def validate_boundary_cache_pair(train: BoundaryCache, validation: BoundaryCache) -> None:
    overlap = sorted(
        set(_string_values(train["match_ids"])) & set(_string_values(validation["match_ids"]))
    )
    if overlap:
        raise ValueError(f"Train/validation match ID leakage detected: {overlap[:10]}")
    train_compatibility = train.extraction_compatibility
    validation_compatibility = validation.extraction_compatibility
    differing = [
        name
        for name in train_compatibility
        if train_compatibility[name] != validation_compatibility.get(name)
    ]
    if differing:
        raise ValueError(f"Train/validation cache extraction compatibility mismatch: {differing}")


def build_method_targets(cache: BoundaryCache, method: str) -> MethodTargets:
    if method not in METHODS:
        raise ValueError(f"Unknown BoundaryVAR method {method!r}; choose from {METHODS}")
    candidates = cache["joint_candidate_mask"].astype(np.bool_, copy=True)
    supplied_supervision = cache["supervision_mask"].astype(np.bool_, copy=False)
    joint_labels = cache["joint_labels"].astype(np.int64, copy=False)
    clean = _cohort_mask(cache, "clean")
    severity_2 = _cohort_mask(cache, PRIMARY_COHORT)
    severity_4 = _cohort_mask(cache, "severity_4")
    between = _cohort_mask(cache, "between")

    expected_candidates = {
        "severity_2": np.asarray([False, True, True, False]),
        "severity_4": np.asarray([False, False, True, True]),
    }
    for name, cohort in (("severity_2", severity_2), ("severity_4", severity_4)):
        if not np.all(candidates[cohort] == expected_candidates[name]):
            raise ValueError(f"{name} rows must have joint candidate mask {expected_candidates[name].astype(int).tolist()}")
    if clean.any():
        if (joint_labels[clean] < 0).any() or (joint_labels[clean] >= len(JOINT_LABELS)).any():
            raise ValueError("clean rows must contain joint_labels in [0, 3]")
        expected_clean = np.eye(len(JOINT_LABELS), dtype=np.bool_)[joint_labels[clean]]
        if not np.all(candidates[clean] == expected_clean):
            raise ValueError("clean joint_candidate_mask rows must be singleton masks matching joint_labels")
    if ((severity_2 | severity_4) & (joint_labels >= 0)).any():
        raise ValueError("severity_2 and severity_4 joint_labels must be -1")
    if ((joint_labels < -1) | (joint_labels >= len(JOINT_LABELS))).any():
        raise ValueError("joint_labels must be in [0, 3] or -1")
    historical = cache["historical_labels"]
    if ((historical < -1) | (historical >= len(HISTORICAL_LABELS))).any():
        raise ValueError("historical_labels must be in [0, 2] or -1")
    if (clean & (historical < 0)).any() or (~clean & (historical >= 0)).any():
        raise ValueError("historical_labels must be non-negative exactly on the clean cohort")

    supervised = supplied_supervision & ~between & candidates.any(axis=1)
    if method == "clean_only":
        supervised &= clean
    soft_targets = np.zeros((len(cache), len(JOINT_LABELS)), dtype=np.float32)
    hard_labels = np.full(len(cache), -1, dtype=np.int64)
    hard_labels[clean] = joint_labels[clean]
    hard_labels[severity_2] = 1
    hard_labels[severity_4] = 2
    supervised_hard = supervised & (hard_labels >= 0)
    hard_targets = np.eye(len(JOINT_LABELS), dtype=np.float32)[hard_labels.clip(min=0)]
    soft_targets[supervised_hard] = hard_targets[supervised_hard]
    soft_targets[supervised & severity_2] = np.asarray([0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    soft_targets[supervised & severity_4] = np.asarray([0.0, 0.0, 0.5, 0.5], dtype=np.float32)
    return MethodTargets(supervised, candidates, soft_targets, hard_labels)


def match_disjoint_split(
    match_ids: np.ndarray,
    split_seed: int,
    calibration_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be in (0, 1)")
    matches = np.asarray([str(value) for value in match_ids], dtype=np.str_)
    if matches.ndim != 1 or matches.size < 1 or any(not value for value in matches):
        raise ValueError("match_ids must be a non-empty vector of non-empty strings")
    unique_matches = sorted(set(matches.tolist()))
    ranked = sorted(
        (
            hashlib.sha256(f"{int(split_seed)}\0{match}".encode("utf-8")).hexdigest(),
            match,
        )
        for match in unique_matches
    )
    if len(unique_matches) == 1:
        calibration_matches: set[str] = set()
    else:
        calibration_count = int(math.floor(len(unique_matches) * calibration_fraction + 0.5))
        calibration_count = min(max(calibration_count, 1), len(unique_matches) - 1)
        calibration_matches = {match for _, match in ranked[:calibration_count]}
    calibration = np.asarray([match in calibration_matches for match in matches], dtype=np.bool_)
    fit = ~calibration
    if set(matches[fit]) & set(matches[calibration]):
        raise RuntimeError("Internal error: fit/calibration match overlap")
    return fit, calibration


def match_partition_fingerprint(match_ids: np.ndarray, rows: np.ndarray) -> str:
    matches = sorted(set(_string_values(np.asarray(match_ids)[np.asarray(rows, dtype=np.bool_)])))
    payload = json.dumps(matches, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _binary_offence_class_weights(
    cache: BoundaryCache,
    targets: MethodTargets,
    fit_rows: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, dict]:
    if mode not in {"binary_offence", "binary_offence_component"}:
        raise ValueError(f"Unsupported binary offence class-weighting mode: {mode!r}")
    fit_supervised = np.asarray(fit_rows, dtype=np.bool_) & targets.supervision_mask
    clean = _cohort_mask(cache, "clean")
    grey_area = _cohort_mask(cache, "severity_2") | _cohort_mask(cache, "severity_4")
    no_offence = fit_supervised & clean & (cache["joint_labels"] == 0)
    offence = fit_supervised & ((clean & (cache["joint_labels"] > 0)) | grey_area)
    class_counts = np.asarray([no_offence.sum(), offence.sum()], dtype=np.int64)
    if (class_counts == 0).any():
        raise ValueError(
            f"training.class_weighting={mode!r} requires both binary classes "
            f"in supervised fit actions; got counts {class_counts.tolist()}"
        )
    total = int(class_counts.sum())
    weights = total / (2.0 * class_counts.astype(np.float64))
    action_weights = np.zeros(len(cache), dtype=np.float64)
    action_weights[no_offence] = weights[0]
    action_weights[offence] = weights[1]
    application = (
        "whole_joint_loss"
        if mode == "binary_offence"
        else "binary_loss_only__sanction_unweighted"
    )
    return action_weights, {
        "name": mode,
        "application": application,
        "algorithm": "w_c=N/(2*N_c) using only fit & targets.supervision_mask",
        "label_policy": {
            "0": "clean rows with joint_label==0",
            "1": "clean offences and supervised severity-2/severity-4 rows",
            "excluded": "Between and all rows outside fit & targets.supervision_mask",
        },
        "fit_class_counts": {"0": int(class_counts[0]), "1": int(class_counts[1])},
        "class_weights": {"0": float(weights[0]), "1": float(weights[1])},
        "supervised_action_count": total,
        "fit_match_fingerprint": match_partition_fingerprint(cache["match_ids"], fit_rows),
    }


def load_boundary_config(path: str | Path) -> dict:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    config = deepcopy(config)
    for section, key in (
        ("data", "train_cache"),
        ("data", "validation_cache"),
        ("training", "output_dir"),
    ):
        value = config.get(section, {}).get(key)
        if not value:
            raise ValueError(f"Missing configuration value {section}.{key}")
        config[section][key] = str((config_path.parent / value).resolve())
    config["config_path"] = str(config_path)
    _validate_boundary_config(config)
    return config


def _validate_boundary_config(config: dict) -> None:
    model = config.get("model", {})
    training = config.get("training", {})
    if int(model.get("input_dim", 0)) < 1 or int(model.get("hidden_dim", 0)) < 1:
        raise ValueError("model.input_dim and model.hidden_dim must be positive")
    if model.get("pooling") not in {"max", "mean"}:
        raise ValueError("model.pooling must be 'max' or 'mean'")
    if not 0.0 <= float(model.get("dropout", -1.0)) < 1.0:
        raise ValueError("model.dropout must be in [0, 1)")
    for name in ("epochs", "batch_size"):
        if int(training.get(name, 0)) < 1:
            raise ValueError(f"training.{name} must be positive")
    if float(training.get("learning_rate", 0.0)) <= 0.0:
        raise ValueError("training.learning_rate must be positive")
    if float(training.get("weight_decay", -1.0)) < 0.0:
        raise ValueError("training.weight_decay must be non-negative")
    if not 0.0 < float(training.get("calibration_fraction", 0.0)) < 1.0:
        raise ValueError("training.calibration_fraction must be in (0, 1)")
    class_weighting = training.get("class_weighting", "none")
    allowed_weighting = {"none", "binary_offence", "binary_offence_component"}
    if not isinstance(class_weighting, str) or class_weighting not in allowed_weighting:
        raise ValueError(
            "training.class_weighting must be 'none', 'binary_offence', or 'binary_offence_component'"
        )


def _cohort_counts(cache: BoundaryCache, rows: np.ndarray | None = None) -> dict:
    selected = np.ones(len(cache), dtype=np.bool_) if rows is None else np.asarray(rows, dtype=np.bool_)
    match_ids = _string_values(cache["match_ids"])
    cohorts = {}
    for name in COHORTS:
        cohort_rows = selected & _cohort_mask(cache, name)
        cohorts[name] = {
            "actions": int(cohort_rows.sum()),
            "matches": len({match for match, keep in zip(match_ids, cohort_rows, strict=True) if keep}),
        }
    return {
        "actions": int(selected.sum()),
        "matches": len({match for match, keep in zip(match_ids, selected, strict=True) if keep}),
        "valid_views": int(cache["view_mask"][selected].sum()),
        "cohorts": cohorts,
    }


def _classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: list[str],
) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape:
        raise ValueError("classification labels and predictions must have matching shapes")
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    recalls: dict[str, float | None] = {}
    f1_values: dict[str, float | None] = {}
    supports: dict[str, int] = {}
    for index, name in enumerate(class_names):
        true_positive = int(np.sum((labels == index) & (predictions == index)))
        support = int(np.sum(labels == index))
        predicted_support = int(np.sum(predictions == index))
        false_negative = support - true_positive
        false_positive = predicted_support - true_positive
        matrix[index] = np.bincount(predictions[labels == index], minlength=len(class_names))
        recalls[name] = float(true_positive / support) if support else None
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values[name] = float(2 * true_positive / denominator) if denominator else None
        supports[name] = support
    defined_recalls = [value for value in recalls.values() if value is not None]
    defined_f1 = [value for value in f1_values.values() if value is not None]
    return {
        "labels": class_names,
        "support": int(labels.size),
        "class_support": supports,
        "accuracy": float(np.mean(labels == predictions)) if labels.size else None,
        "balanced_accuracy": float(np.mean(defined_recalls)) if defined_recalls else None,
        "macro_f1": float(np.mean(defined_f1)) if defined_f1 else None,
        "per_class_recall": recalls,
        "per_class_f1": f1_values,
        "confusion_matrix": matrix.tolist(),
    }


def _candidate_metrics(probabilities: np.ndarray, candidates: np.ndarray, rows: np.ndarray) -> dict:
    eligible = np.asarray(rows, dtype=np.bool_) & candidates.any(axis=1)
    if not eligible.any():
        return {
            "support": 0,
            "joint_candidate_nll": None,
            "out_of_set_error": None,
            "out_of_set_probability_mass": None,
        }
    eligible_probabilities = probabilities[eligible]
    eligible_candidates = candidates[eligible]
    mass = np.sum(eligible_probabilities * eligible_candidates, axis=1)
    mass = np.clip(mass, 1e-12, 1.0)
    predictions = eligible_probabilities.argmax(axis=1)
    prediction_is_outside = ~eligible_candidates[np.arange(len(predictions)), predictions]
    return {
        "support": int(eligible.sum()),
        "joint_candidate_nll": float(np.mean(-np.log(mass))),
        "out_of_set_error": float(np.mean(prediction_is_outside)),
        "out_of_set_probability_mass": float(np.mean(1.0 - mass)),
    }


def boundary_metrics(cache: BoundaryCache, probabilities: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(cache), len(JOINT_LABELS)):
        raise ValueError("probabilities must have shape [N, 4]")
    candidates = cache["joint_candidate_mask"]
    supervised = cache["supervision_mask"]
    clean = _cohort_mask(cache, "clean") & (cache["joint_labels"] >= 0)
    severity_2 = _cohort_mask(cache, PRIMARY_COHORT) & supervised
    severity_4 = _cohort_mask(cache, "severity_4") & supervised
    between = _cohort_mask(cache, "between")
    overall = supervised & ~between & candidates.any(axis=1)
    joint_predictions = probabilities.argmax(axis=1)

    clean_joint = _classification_metrics(
        cache["joint_labels"][clean],
        joint_predictions[clean],
        JOINT_LABELS,
    )
    clean_joint["joint_candidate_nll"] = _candidate_metrics(probabilities, candidates, clean)[
        "joint_candidate_nll"
    ]
    historical_rows = clean & (cache["historical_labels"] >= 0)
    historical_predictions = np.minimum(joint_predictions, 2)
    historical = _classification_metrics(
        cache["historical_labels"][historical_rows],
        historical_predictions[historical_rows],
        HISTORICAL_LABELS,
    )
    binary = _classification_metrics(
        (cache["joint_labels"][clean] > 0).astype(np.int64),
        (probabilities[clean, 1:].sum(axis=1) >= 0.5).astype(np.int64),
        ["No Offence", "Offence"],
    )
    sanction_rows = clean & (cache["joint_labels"] > 0)
    sanction = _classification_metrics(
        cache["joint_labels"][sanction_rows] - 1,
        probabilities[sanction_rows, 1:].argmax(axis=1),
        SANCTION_LABELS,
    )
    primary = _candidate_metrics(probabilities, candidates, severity_2)
    return {
        "validation_severity_2_joint_candidate_nll": primary["joint_candidate_nll"],
        "selection": {
            "metric": "validation_severity_2_joint_candidate_nll",
            "direction": "minimize",
            "calibrated": False,
            "value": primary["joint_candidate_nll"],
        },
        "primary_severity_2": primary,
        "overall_supervised": {
            "support": int(overall.sum()),
            "joint_candidate_nll": _candidate_metrics(probabilities, candidates, overall)[
                "joint_candidate_nll"
            ],
        },
        "severity_4": _candidate_metrics(probabilities, candidates, severity_4),
        "clean": {
            "support": int(clean.sum()),
            "joint": clean_joint,
            "historical_three_class": historical,
            "binary_offence": binary,
            "conditional_sanction": sanction,
        },
        "between": {
            "support": int(between.sum()),
            "descriptive_mean_probabilities": {
                name: float(probabilities[between, index].mean()) if between.any() else None
                for index, name in enumerate(JOINT_LABELS)
            },
            "correctness_metrics": "not defined; Between is descriptive only",
        },
    }


def predict_boundary_cache(
    model: BoundaryVARModel,
    cache: BoundaryCache,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(cache), batch_size):
            embeddings = torch.from_numpy(cache["embeddings"][start : start + batch_size]).float()
            view_mask = torch.from_numpy(cache["view_mask"][start : start + batch_size])
            result = model(embeddings, view_mask)
            probabilities = joint_probabilities_numpy(
                result.offence_logits.numpy(),
                result.sanction_logits.numpy(),
            )
            output.append(probabilities)
    return np.concatenate(output).astype(np.float64, copy=False)


def _write_predictions(path: Path, cache: BoundaryCache, probabilities: np.ndarray) -> None:
    names = _cohort_names(cache)
    fields = [
        "action_id",
        "match_id",
        "cohort",
        "supervision_mask",
        "joint_label",
        "historical_label",
        "view_count",
        "view_ids",
        "p_no_offence",
        "p_offence_no_card",
        "p_offence_yellow",
        "p_offence_red",
        "candidate_set",
        "candidate_nll",
        "out_of_set_error",
        "out_of_set_probability_mass",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in range(len(cache)):
            cohort = names[int(cache["cohort_codes"][index])]
            eligible = (
                cohort != "between"
                and bool(cache["supervision_mask"][index])
                and bool(cache["joint_candidate_mask"][index].any())
            )
            mass = float(np.sum(probabilities[index] * cache["joint_candidate_mask"][index])) if eligible else None
            valid_views = cache["view_mask"][index]
            row = {
                "action_id": str(cache["action_ids"][index]),
                "match_id": str(cache["match_ids"][index]),
                "cohort": cohort,
                "supervision_mask": bool(cache["supervision_mask"][index]),
                "joint_label": int(cache["joint_labels"][index]),
                "historical_label": int(cache["historical_labels"][index]),
                "view_count": int(valid_views.sum()),
                "view_ids": json.dumps(_string_values(cache["view_ids"][index][valid_views])),
                **{
                    name: float(probabilities[index, probability_index])
                    for probability_index, name in enumerate(fields[8:12])
                },
                "candidate_set": ";".join(
                    str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])
                )
                if eligible
                else "",
                "candidate_nll": -math.log(max(mass, 1e-12)) if mass is not None else "",
                "out_of_set_error": (
                    float(not bool(cache["joint_candidate_mask"][index, probabilities[index].argmax()]))
                    if eligible
                    else ""
                ),
                "out_of_set_probability_mass": 1.0 - mass if mass is not None else "",
            }
            writer.writerow(row)


def _cache_provenance(cache: BoundaryCache) -> dict:
    if cache.provenance_path is None or cache.provenance is None:
        raise RuntimeError(f"Cache provenance has not been validated: {cache.path}")
    return {
        "path": str(cache.path),
        "sha256": cache.sha256,
        "cache_id": str(cache["cache_id"].reshape(-1)[0]),
        "actions": len(cache),
        "embedding_shape": list(cache["embeddings"].shape),
        "sidecar": {"path": str(cache.provenance_path), "sha256": cache.provenance_sha256},
        "split": cache.provenance["split"],
        "partial": bool(cache.provenance.get("partial", False)),
        "smoke_cache": cache.smoke_cache,
        "complete": cache.provenance_complete,
        "missing_fields": cache.provenance_missing_fields,
        "extraction_compatibility": cache.extraction_compatibility,
    }


def _save_resolved_config(config: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def run_boundary_training(
    config: dict,
    method: str,
    seed: int | None = None,
    train_cache: str | Path | None = None,
    validation_cache: str | Path | None = None,
    output_dir: str | Path | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    learning_rate: float | None = None,
    limit: int | None = None,
    smoke: bool = False,
) -> tuple[Path, dict]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    config = deepcopy(config)
    training = config["training"]
    if seed is not None:
        training["seed"] = int(seed)
    if epochs is not None:
        training["epochs"] = int(epochs)
    if batch_size is not None:
        training["batch_size"] = int(batch_size)
    if learning_rate is not None:
        training["learning_rate"] = float(learning_rate)
    if train_cache is not None:
        config["data"]["train_cache"] = str(Path(train_cache).expanduser().resolve())
    if validation_cache is not None:
        config["data"]["validation_cache"] = str(Path(validation_cache).expanduser().resolve())
    if output_dir is not None:
        training["output_dir"] = str(Path(output_dir).expanduser().resolve())
    smoke_reasons = []
    if smoke:
        smoke_reasons.append("explicit_smoke_request")
    for name, value in (("limit", limit), ("epochs", epochs), ("batch_size", batch_size), ("learning_rate", learning_rate)):
        if value is not None:
            smoke_reasons.append(f"cli_override:{name}")
    smoke = bool(smoke_reasons)
    config["method"] = method
    _validate_boundary_config(config)

    train = load_boundary_cache(config["data"]["train_cache"])
    validation = load_boundary_cache(config["data"]["validation_cache"])
    load_and_validate_cache_provenance(train, "train")
    load_and_validate_cache_provenance(validation, "validation")
    validate_boundary_cache_pair(train, validation)
    for split_name, cache in (("train", train), ("validation", validation)):
        if not cache.provenance_complete:
            smoke_reasons.append(f"incomplete_{split_name}_provenance")
        if (
            cache.provenance.get("partial")
            or cache.provenance.get("smoke_cache")
            or cache.provenance.get("limit") is not None
            or cache.provenance["cache_identity"].get("limit") is not None
        ):
            smoke_reasons.append(f"partial_{split_name}_cache")
    if limit is not None:
        for cache in (train, validation):
            cache.arrays = {
                name: value if name in {"cohort_names", "cache_id"} else value[:limit].copy()
                for name, value in cache.arrays.items()
            }
            _validate_cache(cache.arrays, cache.path)
    smoke = bool(smoke or train.smoke_cache or validation.smoke_cache)
    training["smoke"] = smoke
    for split_name, cache in (("training", train), ("validation", validation)):
        if not _cohort_mask(cache, PRIMARY_COHORT).any():
            raise ValueError(f"Primary cohort '{PRIMARY_COHORT}' is absent from the {split_name} cache")
    if not (_cohort_mask(validation, PRIMARY_COHORT) & validation["supervision_mask"]).any():
        raise ValueError("Validation primary cohort has no supervised candidate sets for checkpoint selection")
    if train["embeddings"].shape[-1] != int(config["model"]["input_dim"]):
        raise ValueError("model.input_dim does not match the training embedding dimension")
    if validation["embeddings"].shape[-1] != train["embeddings"].shape[-1]:
        raise ValueError("Training and validation embedding dimensions differ")

    split_seed = int(training["split_seed"])
    fit, calibration = match_disjoint_split(
        train["match_ids"],
        split_seed,
        float(training["calibration_fraction"]),
    )
    targets = build_method_targets(train, method)
    fit_supervised = fit & targets.supervision_mask
    if not fit_supervised.any():
        raise ValueError(f"No supervised fit actions remain for method '{method}'")
    action_weights = None
    weighting_summary = None
    class_weighting = training.get("class_weighting", "none")
    if class_weighting in {"binary_offence", "binary_offence_component"}:
        action_weights, weighting_summary = _binary_offence_class_weights(
            train,
            targets,
            fit,
            class_weighting,
        )
    fit_match_fingerprint = match_partition_fingerprint(train["match_ids"], fit)
    split_summary = {
        "hash": "SHA256(f'{split_seed}\\0{match_id}'), matches ranked by digest",
        "split_seed": split_seed,
        "training_seed_independent": True,
        "calibration_fraction": float(training["calibration_fraction"]),
        "fit_match_overlap_with_calibration": [],
        "partition_fingerprint_algorithm": "SHA256(JSON array of sorted unique match IDs)",
        "fit_match_fingerprint": fit_match_fingerprint,
        "calibration_match_fingerprint": match_partition_fingerprint(train["match_ids"], calibration),
        "train": {"fit": _cohort_counts(train, fit), "calibration": _cohort_counts(train, calibration)},
        "validation": _cohort_counts(validation),
        "fit_gradient_actions": int(fit_supervised.sum()),
        "calibration_used_for_training_or_selection": False,
        "limit": limit,
        "smoke": smoke,
        "smoke_reasons": sorted(set(smoke_reasons)),
        "train_provenance_complete": train.provenance_complete,
        "validation_provenance_complete": validation.provenance_complete,
    }
    if weighting_summary is not None:
        split_summary["class_weighting"] = weighting_summary

    training_seed = int(training["seed"])
    output_root = Path(training["output_dir"]).expanduser().resolve()
    run_dir = output_root / f"boundaryvar-{method}" / f"seed-{training_seed}" / new_run_id()
    run_dir.mkdir(parents=True, exist_ok=False)
    training["output_dir"] = str(output_root)
    config["data"]["train_cache"] = str(train.path)
    config["data"]["validation_cache"] = str(validation.path)
    _save_resolved_config(config, run_dir / "resolved_config.yaml")
    write_json(run_dir / "environment.json", environment_info())
    write_json(run_dir / "split_summary.json", split_summary)
    source = source_provenance(config)
    source_files = {}
    package_dir = Path(__file__).resolve().parent
    for path in (
        Path(__file__).resolve(),
        *(
            package_dir / name
            for name in ("boundary_model.py", "objectives.py", "runtime.py", "features.py", "transforms.py", "video.py")
        ),
        package_dir.parents[1] / "experiments" / "train_boundary.py",
    ):
        if path.is_file():
            source_files[str(path)] = _sha256(path)
    write_json(
        run_dir / "source.json",
        {
            **source,
            "source_files_sha256": source_files,
            "train_cache": _cache_provenance(train),
            "validation_cache": _cache_provenance(validation),
        },
    )

    set_reproducibility(training_seed, bool(training.get("deterministic", True)))
    model = BoundaryVARModel(
        input_dim=int(config["model"]["input_dim"]),
        hidden_dim=int(config["model"]["hidden_dim"]),
        dropout=float(config["model"]["dropout"]),
        pooling=config["model"]["pooling"],
    ).cpu()
    initial_parameter_sha256 = _initial_parameter_sha256(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    fit_indices = np.flatnonzero(fit)
    generator = torch.Generator().manual_seed(training_seed)
    best_nll = float("inf")
    best_epoch = None
    final_metrics = None
    final_probabilities = None
    batch_order_digest = hashlib.sha256()
    history = []

    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        permutation = torch.randperm(len(fit_indices), generator=generator).numpy()
        loss_total = 0.0
        loss_actions = 0
        loss_weight_total = 0.0
        for start in range(0, len(fit_indices), int(training["batch_size"])):
            batch_number = start // int(training["batch_size"])
            indices = fit_indices[permutation[start : start + int(training["batch_size"])]]
            _update_batch_order_digest(
                batch_order_digest,
                epoch,
                batch_number,
                train["action_ids"][indices],
            )
            supervised = torch.from_numpy(targets.supervision_mask[indices])
            if not supervised.any():
                continue
            batch_weights = (
                torch.from_numpy(action_weights[indices])
                if action_weights is not None
                else None
            )
            embeddings = torch.from_numpy(train["embeddings"][indices]).float()
            view_mask = torch.from_numpy(train["view_mask"][indices])
            result = model(embeddings, view_mask)
            if class_weighting == "binary_offence_component":
                if method == "candidate":
                    loss = candidate_set_offence_component_nll(
                        result.offence_logits,
                        result.sanction_logits,
                        torch.from_numpy(targets.candidate_mask[indices]),
                        supervised,
                        sample_weights=batch_weights,
                    )
                elif method == "soft":
                    loss = soft_target_offence_component_cross_entropy(
                        result.offence_logits,
                        result.sanction_logits,
                        torch.from_numpy(targets.soft_targets[indices]),
                        supervised,
                        sample_weights=batch_weights,
                    )
                else:
                    loss = joint_offence_component_cross_entropy(
                        result.offence_logits,
                        result.sanction_logits,
                        torch.from_numpy(targets.hard_labels[indices]),
                        supervised,
                        sample_weights=batch_weights,
                    )
            elif method == "candidate":
                loss = candidate_set_nll(
                    result.offence_logits,
                    result.sanction_logits,
                    torch.from_numpy(targets.candidate_mask[indices]),
                    supervised,
                    sample_weights=batch_weights,
                )
            elif method == "soft":
                loss = soft_target_cross_entropy(
                    result.offence_logits,
                    result.sanction_logits,
                    torch.from_numpy(targets.soft_targets[indices]),
                    supervised,
                    sample_weights=batch_weights,
                )
            else:
                loss = joint_cross_entropy(
                    result.offence_logits,
                    result.sanction_logits,
                    torch.from_numpy(targets.hard_labels[indices]),
                    supervised,
                    sample_weights=batch_weights,
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            count = int(supervised.sum())
            if batch_weights is None:
                loss_total += float(loss.detach()) * count
            else:
                weight_sum = float(batch_weights.to(dtype=loss.dtype)[supervised].sum())
                loss_total += float(loss.detach()) * weight_sum
                loss_weight_total += weight_sum
            loss_actions += count

        epoch_probabilities = predict_boundary_cache(model, validation, int(training["batch_size"]))
        epoch_metrics = boundary_metrics(validation, epoch_probabilities)
        selection_nll = epoch_metrics["validation_severity_2_joint_candidate_nll"]
        if selection_nll is None:
            raise ValueError("Validation severity-2 joint candidate NLL is undefined")
        loss_denominator = loss_weight_total if action_weights is not None else loss_actions
        epoch_record = {
            "epoch": epoch,
            "train_loss": loss_total / loss_denominator if loss_denominator else None,
            "train_supervised_actions": loss_actions,
        }
        if action_weights is not None:
            numerator = (
                "w_i * binary_offence_loss_i + conditional_sanction_loss_i"
                if class_weighting == "binary_offence_component"
                else "w_i * joint_loss_i"
            )
            epoch_record["train_loss_reduction"] = (
                f"sum({numerator}) / sum(w_i) per supervised batch; "
                "epoch mean weighted by supervised batch weight sum"
            )
            epoch_record["train_loss_weight_sum"] = loss_weight_total
        epoch_record["validation"] = epoch_metrics
        history.append(epoch_record)
        write_json(run_dir / "history.json", {"method": method, "seed": training_seed, "epochs": history})
        if selection_nll < best_nll:
            best_nll = selection_nll
            best_epoch = epoch
            save_boundary_checkpoint(model, run_dir / "best.safetensors")
        final_metrics = epoch_metrics
        final_probabilities = epoch_probabilities

    save_boundary_checkpoint(model, run_dir / "final.safetensors")
    write_json(run_dir / "final_metrics.json", final_metrics)
    if final_probabilities is None:
        raise RuntimeError("Training finished without final-epoch validation probabilities")
    _write_predictions(run_dir / "final_predictions.csv", validation, final_probabilities)
    if best_epoch is None:
        raise RuntimeError("Training finished without a selected checkpoint")
    load_boundary_checkpoint(model, run_dir / "best.safetensors")
    best_probabilities = predict_boundary_cache(model, validation, int(training["batch_size"]))
    best_metrics = boundary_metrics(validation, best_probabilities)
    if not math.isclose(best_metrics["validation_severity_2_joint_candidate_nll"], best_nll, abs_tol=1e-9):
        raise RuntimeError("Best checkpoint reload did not reproduce its selection metric")
    write_json(run_dir / "best_metrics.json", best_metrics)
    _write_predictions(run_dir / "predictions.csv", validation, best_probabilities)
    metadata = {
        "format_version": 1,
        "checkpoint": "best.safetensors",
        "checkpoint_format": "safetensors",
        "method": method,
        "selection": "raw validation severity-2 joint candidate NLL",
        **model.portable_metadata(),
    }
    write_json(run_dir / "model_metadata.json", metadata)
    training_provenance = {
        "initial_parameter_sha256": initial_parameter_sha256,
        "initial_parameter_hash_algorithm": (
            "SHA256 over sorted name/dtype/shape parameter records with length-prefixed "
            "little-endian raw tensor bytes, captured before optimizer construction"
        ),
        "batch_order_fingerprint": batch_order_digest.hexdigest(),
        "batch_order_fingerprint_algorithm": (
            "SHA256 over length-prefixed canonical JSON epoch/batch/action_ids records "
            "from the existing seeded fit-index randperm and batch slicing"
        ),
        "batch_order_epochs": int(training["epochs"]),
        "batch_size": int(training["batch_size"]),
        "fit_action_count": int(len(fit_indices)),
        "additional_rng_consumption": False,
    }
    write_json(run_dir / "training_provenance.json", training_provenance)
    run_record = {
        "run_id": run_dir.name,
        "experiment": f"boundaryvar-{method}",
        "method": method,
        "seed": training_seed,
        "split_seed": split_seed,
        "smoke": smoke,
        "pipeline_validation_only": smoke,
        "smoke_reasons": sorted(set(smoke_reasons)),
        "test_evaluated": False,
        "best_epoch": best_epoch,
        "best_checkpoint": "best.safetensors",
        "best_checkpoint_restored": True,
        "final_epoch": int(training["epochs"]),
        "final_checkpoint": "final.safetensors",
        "pooling": config["model"]["pooling"],
        "training_provenance": training_provenance,
        "source": source,
        "caches": {
            "train": _cache_provenance(train),
            "validation": _cache_provenance(validation),
        },
        "split_summary": split_summary,
        "metrics": {"best": best_metrics, "final": final_metrics},
        "artifacts": {
            "resolved_config": "resolved_config.yaml",
            "environment": "environment.json",
            "history": "history.json",
            "predictions": "predictions.csv",
            "final_predictions": "final_predictions.csv",
            "final_metrics": "final_metrics.json",
            "training_provenance": "training_provenance.json",
            "model_metadata": "model_metadata.json",
        },
    }
    if weighting_summary is not None:
        run_record["class_weighting"] = weighting_summary
    write_json(run_dir / "run.json", run_record)
    return run_dir, best_metrics


def load_boundary_run(run_dir: str | Path) -> tuple[BoundaryVARModel, dict]:
    run_path = Path(run_dir).expanduser().resolve()
    with (run_path / "model_metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    model = BoundaryVARModel(
        input_dim=int(metadata["input_dim"]),
        hidden_dim=int(metadata["hidden_dim"]),
        dropout=float(metadata["dropout"]),
        pooling=metadata["pooling"],
    )
    state = load_file(str(run_path / metadata["checkpoint"]), device="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, metadata

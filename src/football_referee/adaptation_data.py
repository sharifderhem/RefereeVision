from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .adaptation_config import canonical_sha256, sha256_file
from .boundary_training import (
    BoundaryCache,
    MethodTargets,
    _cohort_counts,
    _cohort_mask,
    build_method_targets,
    load_and_validate_cache_provenance,
    load_boundary_cache,
    match_disjoint_split,
    match_partition_fingerprint,
    validate_boundary_cache_pair,
)
from .features import _read_manifest
from .objectives import JOINT_LABELS
from .transforms import VideoTransform
from .video import decode_video


@dataclass
class AdaptationSplit:
    name: str
    manifest_path: Path
    manifest_sha256: str
    records: list[dict]
    cache: BoundaryCache


@dataclass
class AdaptationData:
    root: Path
    train: AdaptationSplit
    validation: AdaptationSplit
    fit_indices: np.ndarray
    calibration_indices: np.ndarray
    targets: MethodTargets
    audit: dict


@dataclass
class RawAction:
    pixel_values: torch.Tensor
    view_mask: torch.Tensor
    view_ids: list[str]


def _assert_validation_only_path(path: Path) -> None:
    if any(part.lower() in {"test", "tests"} for part in path.parts):
        raise ValueError(f"Test paths are forbidden in BoundaryVAR-Adapt: {path}")


def _load_split(config: dict, name: str) -> AdaptationSplit:
    manifest_key = f"{name}_manifest"
    cache_key = f"{name}_cache"
    manifest_path = Path(config["data"][manifest_key]).resolve()
    cache_path = Path(config["data"][cache_key]).resolve()
    _assert_validation_only_path(manifest_path)
    _assert_validation_only_path(cache_path)
    manifest_hash = sha256_file(manifest_path)
    expected_hash = config["data"]["sha256"][manifest_key]
    if manifest_hash != expected_hash:
        raise ValueError(f"{name} manifest SHA256 does not match the immutable configuration")
    cache = load_boundary_cache(cache_path)
    if cache.sha256 != config["data"]["sha256"][cache_key]:
        raise ValueError(f"{name} cache SHA256 does not match the immutable configuration")
    load_and_validate_cache_provenance(cache, name)
    if not cache.provenance_complete or cache.smoke_cache:
        raise ValueError(f"{name} cache must be complete and non-smoke")
    identity = cache.provenance["cache_identity"]
    if identity.get("manifest_sha256") != manifest_hash:
        raise ValueError(f"{name} cache was not extracted from the configured manifest")
    records = _read_manifest(manifest_path)
    if len(records) != len(cache):
        raise ValueError(f"{name} manifest/cache action counts differ")
    if any(record["split"] != name for record in records):
        raise ValueError(f"{name} manifest contains an unexpected split")
    for record in records:
        for view in record["views"]:
            _assert_validation_only_path(Path(str(view["path"])))
    _validate_static_identity(records, cache)
    return AdaptationSplit(name, manifest_path, manifest_hash, records, cache)


def _validate_static_identity(records: list[dict], cache: BoundaryCache) -> None:
    n_views = cache["view_mask"].shape[1]
    candidate_mask = np.zeros((len(records), len(JOINT_LABELS)), dtype=np.bool_)
    view_mask = np.zeros((len(records), n_views), dtype=np.bool_)
    view_id_width = max(1, max(len(view["view_id"]) for record in records for view in record["views"]))
    view_ids = np.full((len(records), n_views), "", dtype=f"<U{view_id_width}")
    cohort_names = sorted({record["cohort"] for record in records})
    cohort_codes = np.zeros(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        if record["joint_candidate_set"] is not None:
            candidate_mask[index, record["joint_candidate_set"]] = True
        if len(record["views"]) > n_views:
            raise ValueError("Cache has fewer view positions than the manifest")
        view_mask[index, : len(record["views"])] = True
        view_ids[index, : len(record["views"])] = [view["view_id"] for view in record["views"]]
        cohort_codes[index] = cohort_names.index(record["cohort"])
    comparisons = {
        "action_ids": np.asarray([record["action_id"] for record in records], dtype=np.str_),
        "match_ids": np.asarray([record["match_id"] for record in records], dtype=np.str_),
        "joint_labels": np.asarray([record["joint_label"] for record in records], dtype=np.int64),
        "historical_labels": np.asarray([record["historical_label"] for record in records], dtype=np.int64),
        "supervision_mask": np.asarray([record["supervision_mask"] for record in records], dtype=np.bool_),
        "cohort_codes": cohort_codes,
        "joint_candidate_mask": candidate_mask,
        "view_mask": view_mask,
        "view_ids": view_ids,
        "cohort_names": np.asarray(cohort_names, dtype=np.str_),
    }
    for name, expected in comparisons.items():
        if not np.array_equal(cache[name], expected):
            raise ValueError(f"Manifest/cache static identity mismatch: {name}")


def static_identity_fingerprint(split: AdaptationSplit) -> str:
    rows = []
    for index, record in enumerate(split.records):
        rows.append(
            {
                "action_id": record["action_id"],
                "match_id": record["match_id"],
                "cohort": record["cohort"],
                "candidate_set": record["joint_candidate_set"],
                "joint_label": record["joint_label"],
                "supervision_mask": record["supervision_mask"],
                "view_ids": [view["view_id"] for view in record["views"]],
                "cache_view_mask": split.cache["view_mask"][index].tolist(),
            }
        )
    return canonical_sha256(rows)


def _assert_expected_counts(actual: dict, expected: dict, prefix: str) -> None:
    for key, expected_value in expected.items():
        if isinstance(expected_value, dict):
            _assert_expected_counts(actual[key], expected_value, f"{prefix}.{key}")
        elif key == "used_for_training_or_selection":
            if actual[key] != expected_value:
                raise ValueError(f"Unexpected {prefix}.{key}")
        elif actual.get(key) != expected_value:
            raise ValueError(f"{prefix}.{key} must be {expected_value}, got {actual.get(key)}")


def load_adaptation_data(config: dict) -> AdaptationData:
    root = Path(config["data"]["root"]).expanduser().resolve()
    _assert_validation_only_path(root)
    train = _load_split(config, "train")
    validation = _load_split(config, "validation")
    validate_boundary_cache_pair(train.cache, validation.cache)
    fit, calibration = match_disjoint_split(
        train.cache["match_ids"],
        int(config["data"]["split_seed"]),
        float(config["data"]["calibration_fraction"]),
    )
    targets = build_method_targets(train.cache, "candidate")
    fit_indices = np.flatnonzero(fit)
    calibration_indices = np.flatnonzero(calibration)
    fit_supervised = fit & targets.supervision_mask
    fit_match_fingerprint = match_partition_fingerprint(train.cache["match_ids"], fit)
    calibration_match_fingerprint = match_partition_fingerprint(train.cache["match_ids"], calibration)
    if fit_match_fingerprint != config["data"]["fit_match_fingerprint"]:
        raise ValueError("Fit match fingerprint does not match the immutable configuration")
    if calibration_match_fingerprint != config["data"]["calibration_match_fingerprint"]:
        raise ValueError("Calibration match fingerprint does not match the immutable configuration")

    train_counts = _cohort_counts(train.cache)
    train_counts["max_views"] = int(train.cache["view_mask"].shape[1])
    fit_counts = _cohort_counts(train.cache, fit)
    fit_counts["supervised_candidate_actions"] = int(fit_supervised.sum())
    calibration_counts = _cohort_counts(train.cache, calibration)
    calibration_counts["used_for_training_or_selection"] = False
    validation_counts = _cohort_counts(validation.cache)
    clean = _cohort_mask(validation.cache, "clean")
    clean_counts = {
        "actions": int(clean.sum()),
        "matches": len(set(validation.cache["match_ids"][clean].tolist())),
        "no_offence": int((clean & (validation.cache["joint_labels"] == 0)).sum()),
        "offence": int((clean & (validation.cache["joint_labels"] > 0)).sum()),
    }
    expected_validation = config["data"]["expected_counts"]["validation"]
    _assert_expected_counts(train_counts, config["data"]["expected_counts"]["train"], "train")
    _assert_expected_counts(fit_counts, config["data"]["expected_counts"]["fit"], "fit")
    _assert_expected_counts(calibration_counts, config["data"]["expected_counts"]["calibration"], "calibration")
    _assert_expected_counts(validation_counts, expected_validation["all"], "validation.all")
    _assert_expected_counts(clean_counts, expected_validation["clean"], "validation.clean")
    for cohort in ("severity_2", "severity_4", "between"):
        cohort_counts = _cohort_counts(validation.cache, _cohort_mask(validation.cache, cohort))
        if cohort == "between":
            cohort_counts["gradient"] = False
        _assert_expected_counts(
            cohort_counts,
            expected_validation[cohort],
            f"validation.{cohort}",
        )
    if int(targets.supervision_mask[fit].sum()) != config["training"]["supervised_fit_actions"]:
        raise ValueError("Unexpected supervised fit-action count")
    if fit.shape[0] != config["training"]["fit_actions_in_order"] + int(calibration.sum()):
        raise ValueError("Unexpected train partition size")
    if len(fit_indices) != config["training"]["fit_actions_in_order"]:
        raise ValueError("The complete fit cohort is required")
    if set(train.cache["match_ids"][fit].tolist()) & set(train.cache["match_ids"][calibration].tolist()):
        raise ValueError("Fit/calibration match leakage")

    audit = {
        "train": _split_audit(train),
        "validation": _split_audit(validation),
        "counts": {
            "train": train_counts,
            "fit": fit_counts,
            "calibration": calibration_counts,
            "validation": {"all": validation_counts, "clean": clean_counts},
        },
        "fit_match_fingerprint": fit_match_fingerprint,
        "calibration_match_fingerprint": calibration_match_fingerprint,
        "train_validation_match_overlap": sorted(
            set(train.cache["match_ids"].tolist()) & set(validation.cache["match_ids"].tolist())
        ),
        "fit_calibration_match_overlap": [],
        "between_fit_actions": int((fit & _cohort_mask(train.cache, "between")).sum()),
        "between_supervised_actions": int((fit & _cohort_mask(train.cache, "between") & targets.supervision_mask).sum()),
        "calibration_used_for_training_or_selection": False,
        "test_accessed": False,
    }
    if audit["train_validation_match_overlap"]:
        raise ValueError("Train/validation match leakage")
    return AdaptationData(root, train, validation, fit_indices, calibration_indices, targets, audit)


def _split_audit(split: AdaptationSplit) -> dict:
    cache = split.cache
    return {
        "manifest": {"path": str(split.manifest_path), "sha256": split.manifest_sha256},
        "cache": {
            "path": str(cache.path),
            "sha256": cache.sha256,
            "cache_id": str(cache["cache_id"].reshape(-1)[0]),
            "provenance_path": str(cache.provenance_path),
            "provenance_sha256": cache.provenance_sha256,
            "extraction_compatibility": cache.extraction_compatibility,
        },
        "static_identity_fingerprint": static_identity_fingerprint(split),
        "actions": len(split.records),
        "valid_views": int(cache["view_mask"].sum()),
        "max_views": int(cache["view_mask"].shape[1]),
        "split": split.name,
    }


def load_raw_action(
    record: dict,
    root: Path,
    config: dict,
    transform: VideoTransform,
    max_views: int | None = None,
) -> RawAction:
    views = []
    view_ids = []
    for view in record["views"]:
        relative = Path(str(view["path"]))
        _assert_validation_only_path(relative)
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError as error:
            raise ValueError(f"View path escapes the configured data root: {relative}") from error
        frames = decode_video(path, int(config["model"]["video"]["num_frames"]))
        video = transform(frames)
        if video.ndim != 4 or not video.dtype.is_floating_point or not torch.isfinite(video).all():
            raise ValueError(f"Decoded view is non-finite or malformed: {path}")
        views.append(video)
        view_ids.append(str(view["view_id"]))
    if not views:
        raise ValueError(f"Action {record['action_id']} has no valid views")
    valid_views = len(views)
    padded_views = valid_views if max_views is None else int(max_views)
    if padded_views < valid_views:
        raise ValueError("max_views cannot be smaller than the action's valid-view count")
    pixel_values = torch.stack(views)
    view_mask = torch.ones(valid_views, dtype=torch.bool)
    if padded_views > valid_views:
        padding = torch.zeros(
            padded_views - valid_views,
            *pixel_values.shape[1:],
            dtype=pixel_values.dtype,
        )
        pixel_values = torch.cat([pixel_values, padding])
        view_mask = torch.cat([view_mask, torch.zeros(padded_views - valid_views, dtype=torch.bool)])
    return RawAction(pixel_values, view_mask, view_ids)


def make_transform(config: dict) -> VideoTransform:
    video_config = {
        "video": config["model"]["video"],
        "augmentation": config["model"]["augmentation"],
    }
    return VideoTransform(video_config, is_train=False)

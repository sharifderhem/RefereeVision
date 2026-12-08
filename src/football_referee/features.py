from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import VideoMAEModel

from .objectives import JOINT_LABELS
from .runtime import source_provenance
from .transforms import VideoTransform
from .video import decode_video


CACHE_SCHEMA_VERSION = 3
_REQUIRED_ARRAYS = {
    "action_ids",
    "match_ids",
    "embeddings",
    "view_mask",
    "view_ids",
    "joint_candidate_mask",
    "joint_labels",
    "historical_labels",
    "supervision_mask",
    "cohort_codes",
    "cohort_names",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extraction_provenance() -> dict:
    source_dir = Path(__file__).resolve().parent
    return {
        "source_sha256": {
            name: _sha256(source_dir / name)
            for name in ("features.py", "transforms.py", "video.py")
        },
        "runtime_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
        },
    }


def _full_commit_hash(value) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{40}", value):
        return value.lower()
    return None


def _local_backbone_identity(path: Path) -> dict:
    if path.is_file():
        files = [path]
        base = path.parent
    else:
        weight_names = {"pytorch_model.bin", "pytorch_model.bin.index.json", "model.safetensors.index.json"}
        files = [
            candidate
            for candidate in path.iterdir()
            if candidate.is_file()
            and (candidate.name == "config.json" or candidate.name in weight_names or candidate.suffix == ".safetensors")
        ]
        base = path
    if not files:
        raise ValueError(f"Local backbone has no config or supported weight files: {path}")
    file_hashes = {path.relative_to(base).as_posix(): _sha256(path) for path in sorted(files)}
    digest = hashlib.sha256()
    for name, file_hash in sorted(file_hashes.items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_hash.encode("ascii"))
        digest.update(b"\n")
    return {"local_sha256": digest.hexdigest(), "local_files": file_hashes}


def _backbone_identity(config: dict) -> dict:
    name = str(config["model"]["name"])
    requested_revision = config["model"].get("revision")
    local_path = Path(name).expanduser()
    identity = {
        "name": name,
        "requested_revision": requested_revision,
        "resolved_revision": None,
        "revision_source": None,
        "local_sha256": None,
        "local_files": None,
    }
    if local_path.exists():
        identity.update(_local_backbone_identity(local_path.resolve()))
        return identity

    try:
        snapshot = snapshot_download(
            repo_id=name,
            revision=requested_revision,
            local_files_only=True,
        )
    except OSError:
        return identity
    resolved_revision = _full_commit_hash(Path(snapshot).name)
    if resolved_revision is not None:
        identity["resolved_revision"] = resolved_revision
        identity["revision_source"] = "huggingface_hub_snapshot"
    return identity


def _refresh_backbone_identity(config: dict, model: VideoMAEModel, current: dict) -> dict:
    if current["local_sha256"] is not None:
        return current
    resolved = _backbone_identity(config)
    if resolved["resolved_revision"] is not None:
        return resolved
    model_revision = _full_commit_hash(getattr(model.config, "_commit_hash", None))
    if model_revision is not None:
        return {
            **current,
            "resolved_revision": model_revision,
            "revision_source": "model_config",
        }
    return current


def _read_manifest(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid manifest JSON on line {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Manifest line {line_number} must be a JSON object")
            records.append(_validate_record(row, line_number))
    if not records:
        raise ValueError(f"Manifest contains no actions: {path}")

    seen = set()
    for record in records:
        key = (record["split"], record["action_id"])
        if key in seen:
            raise ValueError(f"Duplicate action '{key[1]}' in split '{key[0]}'")
        seen.add(key)
    return records


def _validate_record(row: dict, line_number: int) -> dict:
    required = {
        "action_id",
        "split",
        "match_id",
        "cohort",
        "joint_candidate_set",
        "joint_label",
        "historical_label",
        "supervision_mask",
        "view_count",
        "views",
    }
    missing = required - row.keys()
    if missing:
        raise ValueError(f"Manifest line {line_number} is missing fields: {sorted(missing)}")

    split = str(row["split"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", split):
        raise ValueError(f"Manifest line {line_number} has an unsafe split name: {split!r}")
    action_id = str(row["action_id"])
    if not action_id:
        raise ValueError(f"Manifest line {line_number} has an empty action_id")
    match_id = row["match_id"]
    if not isinstance(match_id, str) or not match_id.strip():
        raise ValueError(f"Manifest line {line_number} has an empty or non-string match_id")

    views = row["views"]
    if not isinstance(views, list) or not views:
        raise ValueError(f"Manifest line {line_number} must contain at least one view")
    if row["view_count"] != len(views) or not isinstance(row["view_count"], int):
        raise ValueError(f"Manifest line {line_number} has an invalid view_count")
    normalized_views = []
    seen_view_ids = set()
    for view in views:
        if not isinstance(view, dict) or "path" not in view or "view_id" not in view:
            raise ValueError(f"Manifest line {line_number} has an invalid view entry")
        relative_path = Path(str(view["path"]))
        view_id = str(view["view_id"])
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Manifest line {line_number} view paths must remain relative to the data root")
        if not view_id or view_id in seen_view_ids:
            raise ValueError(f"Manifest line {line_number} has an empty or duplicate view_id")
        seen_view_ids.add(view_id)
        normalized_views.append({"path": relative_path, "view_id": view_id})

    candidates = row["joint_candidate_set"]
    if candidates is not None:
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"Manifest line {line_number} candidate sets must be non-empty lists or null")
        if any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < len(JOINT_LABELS) for value in candidates):
            raise ValueError(f"Manifest line {line_number} candidate indices must be integers in [0, 3]")
        if len(set(candidates)) != len(candidates):
            raise ValueError(f"Manifest line {line_number} contains duplicate candidate indices")

    joint_label = row["joint_label"]
    if joint_label is not None and (
        isinstance(joint_label, bool)
        or not isinstance(joint_label, int)
        or not 0 <= joint_label < len(JOINT_LABELS)
    ):
        raise ValueError(f"Manifest line {line_number} joint_label must be null or an integer in [0, 3]")
    expected_joint_label = candidates[0] if candidates is not None and len(candidates) == 1 else None
    if joint_label != expected_joint_label:
        raise ValueError(
            f"Manifest line {line_number} joint_label must equal its singleton candidate index or be null"
        )

    historical_label = row["historical_label"]
    if historical_label is not None and (
        isinstance(historical_label, bool)
        or not isinstance(historical_label, int)
        or not 0 <= historical_label < 3
    ):
        raise ValueError(f"Manifest line {line_number} historical_label must be null or an integer in [0, 2]")
    if not isinstance(row["supervision_mask"], bool):
        raise ValueError(f"Manifest line {line_number} supervision_mask must be boolean")

    return {
        "action_id": action_id,
        "split": split,
        "match_id": match_id,
        "cohort": str(row["cohort"]),
        "joint_candidate_set": candidates,
        "joint_label": -1 if joint_label is None else joint_label,
        "historical_label": -1 if historical_label is None else historical_label,
        "supervision_mask": row["supervision_mask"],
        "views": normalized_views,
    }


def _cache_identity(
    config: dict,
    manifest_sha256: str,
    split: str,
    limit: int | None,
    backbone: dict,
    extraction_code: dict,
) -> dict:
    source = source_provenance(config)
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "split": split,
        "limit": limit,
        "manifest_sha256": manifest_sha256,
        "data_root": str(Path(config["data"]["root"]).expanduser().resolve()),
        "backbone": backbone,
        "extraction_code": extraction_code,
        "transform": _transform_settings(config),
        "source_config_sha256": source["config_sha256"],
        "code_revision": source["code_revision"],
    }


def _transform_settings(config: dict) -> dict:
    return {
        "class": "VideoTransform",
        "is_train": False,
        "num_frames": config["video"]["num_frames"],
        "frame_size": config["video"]["frame_size"],
        "mean": VideoTransform.MEAN,
        "std": VideoTransform.STD,
    }


def _cache_paths(output_dir: Path, split: str, limit: int | None) -> tuple[Path, Path]:
    suffix = "" if limit is None else f".limit-{limit}"
    cache_path = output_dir / f"{split}{suffix}.npz"
    return cache_path, output_dir / f"{split}{suffix}.provenance.json"


def _resume_cache(
    cache_path: Path,
    provenance_path: Path,
    identity: dict,
    identity_sha256: str,
    expected_actions: int,
) -> bool:
    if not cache_path.exists() and not provenance_path.exists():
        return False
    if not cache_path.is_file() or not provenance_path.is_file():
        raise FileExistsError(f"Incomplete cache artifact pair for {cache_path.stem}; use another output directory")
    with provenance_path.open(encoding="utf-8") as handle:
        provenance = json.load(handle)
    if provenance.get("cache_identity") != identity or provenance.get("cache_sha256") != identity_sha256:
        raise ValueError(f"Existing cache {cache_path} belongs to a different config or manifest")
    with np.load(cache_path, allow_pickle=False) as arrays:
        if not _REQUIRED_ARRAYS.issubset(arrays.files):
            raise ValueError(f"Existing cache {cache_path} is missing required arrays")
        if arrays["action_ids"].shape != (expected_actions,):
            raise ValueError(f"Existing cache {cache_path} has an unexpected action count")
        if "cache_id" in arrays.files and str(arrays["cache_id"].item()) != identity_sha256:
            raise ValueError(f"Existing cache {cache_path} does not match its provenance")
    return True


def _encode_split(
    records: list[dict],
    config: dict,
    model: VideoMAEModel,
    transform: VideoTransform,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    data_root = Path(config["data"]["root"]).expanduser().resolve()
    max_views = max(len(record["views"]) for record in records)
    hidden_size = int(model.config.hidden_size)
    action_ids = np.asarray([record["action_id"] for record in records], dtype=np.str_)
    match_ids = np.asarray([record["match_id"] for record in records], dtype=np.str_)
    embeddings = np.zeros((len(records), max_views, hidden_size), dtype=np.float32)
    view_mask = np.zeros((len(records), max_views), dtype=np.bool_)
    view_id_width = max(1, max(len(view["view_id"]) for record in records for view in record["views"]))
    view_ids = np.full((len(records), max_views), "", dtype=f"<U{view_id_width}")
    joint_candidate_mask = np.zeros((len(records), len(JOINT_LABELS)), dtype=np.bool_)
    joint_labels = np.asarray([record["joint_label"] for record in records], dtype=np.int64)
    historical_labels = np.asarray([record["historical_label"] for record in records], dtype=np.int64)
    supervision_mask = np.asarray([record["supervision_mask"] for record in records], dtype=np.bool_)

    for action_index, record in enumerate(records):
        if record["joint_candidate_set"] is not None:
            joint_candidate_mask[action_index, record["joint_candidate_set"]] = True

    cohort_names = np.asarray(sorted({record["cohort"] for record in records}), dtype=np.str_)
    cohort_lookup = {name: index for index, name in enumerate(cohort_names)}
    cohort_codes = np.asarray([cohort_lookup[record["cohort"]] for record in records], dtype=np.int64)
    view_chunk_size = int(config["model"].get("view_chunk_size", 0))

    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            flat_videos = []
            locations = []
            for action_index, record in enumerate(records[start : start + batch_size], start=start):
                for view_index, view in enumerate(record["views"]):
                    clip_path = (data_root / view["path"]).resolve()
                    try:
                        clip_path.relative_to(data_root)
                    except ValueError as error:
                        raise ValueError(f"View path escapes the data root: {view['path']}") from error
                    frames = decode_video(clip_path, config["video"]["num_frames"])
                    flat_videos.append(transform(frames))
                    locations.append((action_index, view_index))
                    view_mask[action_index, view_index] = True
                    view_ids[action_index, view_index] = view["view_id"]

            pixel_values = torch.stack(flat_videos).to(device)
            encoded_chunks = []
            for chunk in pixel_values.split(view_chunk_size or pixel_values.shape[0]):
                output = model(pixel_values=chunk)
                encoded = output.last_hidden_state.mean(dim=1)
                if encoded.shape[-1] != hidden_size:
                    raise ValueError("Backbone hidden size does not match its configuration")
                encoded_chunks.append(encoded.to(dtype=torch.float32).cpu().numpy())
            encoded_views = np.concatenate(encoded_chunks)
            for location, embedding in zip(locations, encoded_views, strict=True):
                embeddings[location] = embedding

    return {
        "action_ids": action_ids,
        "match_ids": match_ids,
        "embeddings": embeddings,
        "view_mask": view_mask,
        "view_ids": view_ids,
        "joint_candidate_mask": joint_candidate_mask,
        "joint_labels": joint_labels,
        "historical_labels": historical_labels,
        "supervision_mask": supervision_mask,
        "cohort_codes": cohort_codes,
        "cohort_names": cohort_names,
    }


def _atomic_write(
    cache_path: Path,
    provenance_path: Path,
    arrays: dict[str, np.ndarray],
    provenance: dict,
) -> None:
    cache_fd, cache_temp_name = tempfile.mkstemp(prefix=f".{cache_path.name}.", dir=cache_path.parent)
    provenance_fd, provenance_temp_name = tempfile.mkstemp(
        prefix=f".{provenance_path.name}.",
        dir=provenance_path.parent,
    )
    cache_temp = Path(cache_temp_name)
    provenance_temp = Path(provenance_temp_name)
    try:
        with os.fdopen(cache_fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        with os.fdopen(provenance_fd, "w", encoding="utf-8") as handle:
            json.dump(provenance, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(cache_temp, cache_path)
        os.replace(provenance_temp, provenance_path)
    finally:
        cache_temp.unlink(missing_ok=True)
        provenance_temp.unlink(missing_ok=True)


def cache_features(
    config: dict,
    manifest_path: str | Path,
    output_dir: str | Path,
    batch_size: int = 2,
    limit: int | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Path]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive when provided")
    manifest_path = Path(manifest_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records = _read_manifest(manifest_path)
    manifest_sha256 = _sha256(manifest_path)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    grouped_records = {}
    for record in records:
        grouped_records.setdefault(record["split"], []).append(record)
    if limit is not None:
        grouped_records = {split: split_records[:limit] for split, split_records in grouped_records.items()}

    model = None
    backbone = _backbone_identity(config)
    extraction_code = _extraction_provenance()
    results = {}
    for split, split_records in grouped_records.items():
        identity = _cache_identity(
            config,
            manifest_sha256,
            split,
            limit,
            backbone,
            extraction_code,
        )
        identity_sha256 = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cache_path, provenance_path = _cache_paths(output_dir, split, limit)
        if _resume_cache(cache_path, provenance_path, identity, identity_sha256, len(split_records)):
            results[split] = cache_path
            continue

        if model is None:
            model_kwargs = {}
            if config["model"].get("revision") is not None:
                model_kwargs["revision"] = config["model"]["revision"]
            model = VideoMAEModel.from_pretrained(config["model"]["name"], **model_kwargs)
            model.requires_grad_(False)
            model.eval()
            model.to(device)
        refreshed_backbone = _refresh_backbone_identity(config, model, backbone)
        if refreshed_backbone != backbone:
            backbone = refreshed_backbone
            identity = _cache_identity(
                config,
                manifest_sha256,
                split,
                limit,
                backbone,
                extraction_code,
            )
            identity_sha256 = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if _resume_cache(cache_path, provenance_path, identity, identity_sha256, len(split_records)):
                results[split] = cache_path
                continue
        transform = VideoTransform(config, is_train=False)
        arrays = _encode_split(split_records, config, model, transform, batch_size, device)
        arrays["cache_id"] = np.asarray(identity_sha256)
        provenance = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "cache_sha256": identity_sha256,
            "cache_identity": identity,
            "cache_file": cache_path.name,
            "split": split,
            "limit": limit,
            "partial": limit is not None,
            "smoke_cache": limit is not None,
            "evaluation_performed": False,
            "manifest": {
                "path": str(manifest_path),
                "sha256": manifest_sha256,
            },
            **source_provenance(config),
            "backbone": {
                **backbone,
                "hidden_size": int(model.config.hidden_size),
                "frozen": True,
            },
            "extraction_code": extraction_code,
            "transform": _transform_settings(config),
            "storage": {
                "embedding_compute_dtype": "float32",
                "embedding_storage_dtype": str(arrays["embeddings"].dtype),
            },
            "counts": {
                "actions": len(split_records),
                "valid_views": int(arrays["view_mask"].sum()),
                "max_views": int(arrays["view_mask"].shape[1]),
            },
            "shapes": {name: list(value.shape) for name, value in arrays.items() if name != "cache_id"},
            "dtypes": {name: str(value.dtype) for name, value in arrays.items()},
            "device": str(device),
        }
        _atomic_write(cache_path, provenance_path, arrays, provenance)
        results[split] = cache_path

    return results

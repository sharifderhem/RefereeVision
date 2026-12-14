from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import load_file, save_file
from torch import nn

from .boundary_training import (
    BoundaryCache,
    _cache_provenance,
    _cohort_counts,
    _cohort_mask,
    _initial_parameter_sha256,
    _update_batch_order_digest,
    boundary_metrics,
    build_method_targets,
    load_and_validate_cache_provenance,
    load_boundary_cache,
    match_disjoint_split,
    match_partition_fingerprint,
    validate_boundary_cache_pair,
)
from .objectives import JOINT_LABELS, joint_cross_entropy, joint_probabilities, joint_probabilities_numpy
from .runtime import environment_info, new_run_id, set_reproducibility, source_provenance


PROTOCOL_CANONICAL_SHA256 = "c6127564b64b2768cc00ad695e916b5d35bca387c34e58ceb31170b7accac730"
SEEDS = (42, 43, 44)
ARMS = ("control", "direct")
COHORTS = ("clean", "severity_2", "severity_4", "between")
INPUT_NAMES = (
    "train_manifest",
    "validation_manifest",
    "train_cache",
    "validation_cache",
    "train_provenance",
    "validation_provenance",
)
RUN_FILENAMES = (
    "best.safetensors",
    "final.safetensors",
    "predictions.csv",
    "final_predictions.csv",
    "best_metrics.json",
    "final_metrics.json",
    "history.json",
    "run.json",
    "resolved_config.yaml",
    "source.json",
    "environment.json",
    "split_summary.json",
    "model_metadata.json",
    "training_provenance.json",
    "artifact_manifest.json",
)


class DirectJointError(ValueError):
    pass


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise DirectJointError(message)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _nested(record: Any, *keys: str) -> Any:
    value = record
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _reject_json_constant(value: str) -> None:
    raise DirectJointError(f"Non-finite JSON number is forbidden: {value}")


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required JSON record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle, parse_constant=_reject_json_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise DirectJointError(f"Unreadable JSON record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    _check(path.is_file(), f"Required YAML record does not exist: {path}")
    try:
        with path.open(encoding="utf-8") as handle:
            value = yaml.safe_load(handle)
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise DirectJointError(f"Unreadable YAML record {path}: {error}") from error
    _check(isinstance(value, dict), f"Expected a YAML mapping: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _write_yaml(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False)


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    _check(bool(rows), f"Cannot export an empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({column: "" if row.get(column) is None else row.get(column) for column in columns} for row in rows)


def _strings(values: np.ndarray) -> list[str]:
    return [str(value) for value in values.tolist()]


def _environment_record() -> dict[str, Any]:
    record = environment_info()
    normalized = {key: value for key, value in record.items() if key != "captured_at"}
    record["environment_sha256"] = _canonical_hash(normalized)
    return record


def _write_artifact_manifest(output_dir: Path) -> Path:
    path = output_dir / "artifact_manifest.json"
    files = sorted(item for item in output_dir.rglob("*") if item.is_file() and item != path)
    _write_json(path, {"format_version": 1, "files": {item.relative_to(output_dir).as_posix(): _sha256(item) for item in files}})
    return path


def _verify_artifact_manifest(output_dir: Path) -> dict[str, Any]:
    manifest = _read_json(output_dir / "artifact_manifest.json")
    files = manifest.get("files")
    _check(manifest.get("format_version") == 1 and isinstance(files, dict) and files, f"Invalid artifact manifest: {output_dir}")
    root_manifest = output_dir / "artifact_manifest.json"
    actual = {item.relative_to(output_dir).as_posix() for item in output_dir.rglob("*") if item.is_file() and item != root_manifest}
    _check(set(files) == actual, f"Artifact registry differs from files: {output_dir}")
    for name, expected in files.items():
        _check(_is_sha256(expected) and _sha256(output_dir / name) == expected, f"Artifact hash mismatch: {output_dir / name}")
    return manifest


def load_direct_joint_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    config = deepcopy(_read_yaml(config_path))
    canonical = _canonical_hash(config)
    _check(canonical == PROTOCOL_CANONICAL_SHA256, "The immutable direct-joint protocol differs from the pre-registered configuration")
    _check(config["experiment"]["id"] == "boundaryvar-direct-joint" and config["experiment"]["status"] == "pre_registered", "Unexpected experiment or status")
    _check(config["study"]["arms"] == list(ARMS) and config["study"]["seeds"] == list(SEEDS) and config["study"]["expected_new_runs"] == 6, "Study arms or seeds changed")
    _check(config["model"]["input_dim"] == 768 and config["model"]["hidden_dim"] == 128, "Model dimensions changed")
    _check(float(config["model"]["dropout"]) == 0.1 and config["model"]["pooling"] == "masked_max", "Dropout or pooling changed")
    training = config["training"]
    _check(training["device"] == "cpu" and training["deterministic"] is True, "CPU deterministic execution is required")
    _check(training["epochs"] == 30 and training["batch_size"] == 64 and training["batches_per_epoch"] == 36, "Training budget changed")
    _check(training["updates_per_epoch"] == 36 and training["planned_updates"] == 1080 and training["fit_actions"] == 2288, "Update schedule changed")
    _check(float(training["learning_rate"]) == 0.001 and float(training["weight_decay"]) == 0.0001, "Optimizer settings changed")
    _check(config["data"]["split_seed"] == 20260330 and float(config["data"]["calibration_fraction"]) == 0.2, "Frozen split changed")
    _check(all(_is_sha256(value) for value in config["data"]["sha256"].values()), "Input SHA256 registry is invalid")
    _check(set(config["data"]["sha256"]) == set(INPUT_NAMES), "Input SHA256 registry is incomplete")
    bootstrap = config["primary"]["bootstrap"]
    _check(bootstrap["seed"] == 20261217 and bootstrap["replicates"] == 10000 and bootstrap["draws_per_replicate"] == 35, "Primary bootstrap changed")
    _check(bootstrap["quantiles"] == [0.025, 0.975] and bootstrap["quantile_method"] == "linear", "Primary interval changed")
    _check(config["decision"]["secondary_override"] is False and config["decision"]["automatic_test_unlock"] is False, "Decision locks changed")
    config["config_path"] = str(config_path)
    config["config_file_sha256"] = _sha256(config_path)
    config["canonical_config_sha256"] = canonical
    for name in ("train_manifest", "validation_manifest", "train_cache", "validation_cache"):
        config["data"][name] = str((config_path.parent / config["data"][name]).resolve())
    config["data"]["train_provenance"] = str(Path(config["data"]["train_cache"]).with_suffix(".provenance.json"))
    config["data"]["validation_provenance"] = str(Path(config["data"]["validation_cache"]).with_suffix(".provenance.json"))
    for section, key in (("training", "output_root"), ("audit", "output_root"), ("smoke", "output_root"), ("reporting", "output_root")):
        config[section][key] = str((config_path.parent / config[section][key]).resolve())
    return config


def _preflight_inputs(config: dict[str, Any]) -> dict[str, Any]:
    registry = {}
    for name in INPUT_NAMES:
        path = Path(config["data"][name])
        expected = config["data"]["sha256"][name]
        _check(path.is_file(), f"Required scientific input is missing: {name}")
        observed = _sha256(path)
        _check(observed == expected, f"SHA256 mismatch for {name}")
        registry[name] = {"path": str(path), "sha256": observed}
    return registry


def _implementation_source(config: dict[str, Any]) -> dict[str, Any]:
    source = source_provenance(config)
    package = Path(__file__).resolve().parent
    paths = [
        Path(__file__).resolve(),
        package / "boundary_training.py",
        package / "boundary_model.py",
        package / "objectives.py",
        package / "runtime.py",
        package.parents[1] / "experiments" / "run_direct_joint.py",
    ]
    source["source_files_sha256"] = {str(path): _sha256(path) for path in paths if path.is_file()}
    source["source_sha256"] = _canonical_hash(source["source_files_sha256"])
    return source


class ExplicitInvertedDropout(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        _check(0.0 <= probability < 1.0, "Dropout probability must be in [0,1)")
        self.probability = float(probability)
        self.last_mask: torch.Tensor | None = None
        self.training_mask_count = 0

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            self.last_mask = None
            return values
        keep = 1.0 - self.probability
        mask = (torch.rand(values.shape, dtype=torch.float32, device=values.device) < keep).to(dtype=values.dtype) / keep
        self.last_mask = mask.detach().cpu().contiguous()
        self.training_mask_count += 1
        return values * mask


@dataclass
class DirectModelOutput:
    pooled_embeddings: torch.Tensor
    offence_logits: torch.Tensor | None = None
    sanction_logits: torch.Tensor | None = None
    joint_logits: torch.Tensor | None = None


class _DirectJointBase(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.pooling = "max"

    def _project(self, embeddings: torch.Tensor, view_mask: torch.Tensor) -> torch.Tensor:
        _check(embeddings.ndim == 3 and embeddings.shape[-1] == self.input_dim, "Embeddings have an invalid shape")
        _check(view_mask.shape == embeddings.shape[:-1], "View mask shape differs from embeddings")
        _check(embeddings.dtype == torch.float32, "Frozen features must be float32")
        view_mask = view_mask.to(device=embeddings.device, dtype=torch.bool)
        _check(view_mask.any(dim=1).all(), "Every action requires a valid view")
        projected = self.projection(embeddings)
        return projected.masked_fill(~view_mask.unsqueeze(-1), -torch.inf).max(dim=1).values

    def _dropout_module(self) -> ExplicitInvertedDropout:
        module = self.projection[-1]
        _check(isinstance(module, ExplicitInvertedDropout), "Projection lacks explicit dropout")
        return module


class TwoHeadHardControl(_DirectJointBase):
    def __init__(self, input_dim: int = 768, hidden_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__(input_dim, hidden_dim, dropout)
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), ExplicitInvertedDropout(dropout))
        self.offence_head = nn.Linear(hidden_dim, 2)
        self.sanction_head = nn.Linear(hidden_dim, 3)

    def forward(self, embeddings: torch.Tensor, view_mask: torch.Tensor) -> DirectModelOutput:
        pooled = self._project(embeddings, view_mask)
        return DirectModelOutput(pooled, offence_logits=self.offence_head(pooled), sanction_logits=self.sanction_head(pooled))

    def portable_metadata(self) -> dict[str, Any]:
        return {
            "architecture": "TwoHeadHardControl",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "pooling": "max",
            "joint_classes": JOINT_LABELS,
            "joint_probability_rule": "softmax offence and conditional sanction",
        }


class DirectFourWayModel(_DirectJointBase):
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        *,
        projection: nn.Sequential | None = None,
        joint_head: nn.Linear | None = None,
    ) -> None:
        super().__init__(input_dim, hidden_dim, dropout)
        _check((projection is None) == (joint_head is None), "Direct assembly requires both projection and joint head")
        self.projection = projection if projection is not None else nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), ExplicitInvertedDropout(dropout))
        self.joint_head = joint_head if joint_head is not None else nn.Linear(hidden_dim, 4)

    def forward(self, embeddings: torch.Tensor, view_mask: torch.Tensor) -> DirectModelOutput:
        pooled = self._project(embeddings, view_mask)
        return DirectModelOutput(pooled, joint_logits=self.joint_head(pooled))

    def portable_metadata(self) -> dict[str, Any]:
        return {
            "architecture": "DirectFourWayModel",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "pooling": "max",
            "joint_classes": JOINT_LABELS,
            "joint_probability_rule": "direct four-way softmax",
        }


def _new_model(config: dict[str, Any], arm: str) -> _DirectJointBase:
    model_config = config["model"]
    cls = TwoHeadHardControl if arm == "control" else DirectFourWayModel
    return cls(int(model_config["input_dim"]), int(model_config["hidden_dim"]), float(model_config["dropout"])).cpu()


def _output_probabilities(model: _DirectJointBase, output: DirectModelOutput) -> torch.Tensor:
    if isinstance(model, TwoHeadHardControl):
        _check(output.offence_logits is not None and output.sanction_logits is not None, "Control output is incomplete")
        return joint_probabilities(output.offence_logits, output.sanction_logits)
    _check(output.joint_logits is not None, "Direct output is incomplete")
    return torch.softmax(output.joint_logits, dim=-1)


def _subset_hash(model: nn.Module, prefixes: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if not name.startswith(prefixes):
            continue
        tensor = parameter.detach().cpu().contiguous()
        descriptor = json.dumps({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}, separators=(",", ":")).encode("utf-8")
        values = tensor.numpy().tobytes(order="C")
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values)
    return digest.hexdigest()


def _head_hash(head: nn.Linear) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(head.named_parameters()):
        tensor = parameter.detach().cpu().contiguous()
        descriptor = json.dumps({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)}, separators=(",", ":")).encode("utf-8")
        values = tensor.numpy().tobytes(order="C")
        digest.update(len(descriptor).to_bytes(8, "little"))
        digest.update(descriptor)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values)
    return digest.hexdigest()


def _save_model(model: nn.Module, path: Path) -> None:
    save_file({name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}, str(path))


def _load_model_state(model: nn.Module, path: Path) -> None:
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)


def _rng_bytes(state: torch.Tensor) -> bytes:
    _check(state.device.type == "cpu" and state.dtype == torch.uint8, "Global torch RNG state must be CPU uint8")
    return state.detach().contiguous().numpy().tobytes(order="C")


def _load_rng(path: Path) -> torch.Tensor:
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).clone()


def _package_file_hashes(package_dir: Path) -> dict[str, str]:
    return {path.name: _sha256(path) for path in sorted(package_dir.iterdir()) if path.is_file()}


def _construct_initialization(config: dict[str, Any], seed: int, package_dir: Path) -> dict[str, Any]:
    package_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(seed, True)
    control = TwoHeadHardControl(768, 128, 0.1).cpu()
    rng_state = torch.get_rng_state().clone()
    projection = deepcopy(control.projection)
    direct_head = nn.Linear(128, 4).cpu()
    direct_head_hash = _head_hash(direct_head)
    torch.set_rng_state(rng_state)
    direct = DirectFourWayModel(768, 128, 0.1, projection=projection, joint_head=direct_head).cpu()
    shared_projection_hash = _subset_hash(control, ("projection.",))
    _check(_subset_hash(direct, ("projection.",)) == shared_projection_hash, f"seed={seed}: direct projection differs after deepcopy")
    control_path = package_dir / "control.safetensors"
    direct_path = package_dir / "direct.safetensors"
    rng_path = package_dir / "rng_state.bin"
    _save_model(control, control_path)
    _save_model(direct, direct_path)
    rng_path.write_bytes(_rng_bytes(rng_state))
    record = {
        "format_version": 1,
        "seed": seed,
        "control_initial_parameter_sha256": _initial_parameter_sha256(control),
        "direct_initial_parameter_sha256": _initial_parameter_sha256(direct),
        "shared_projection_sha256": shared_projection_hash,
        "control_offence_head_sha256": _head_hash(control.offence_head),
        "control_sanction_head_sha256": _head_hash(control.sanction_head),
        "direct_joint_head_sha256": direct_head_hash,
        "global_torch_rng_sha256": hashlib.sha256(_rng_bytes(rng_state)).hexdigest(),
        "global_torch_rng_length": len(_rng_bytes(rng_state)),
        "construction_order": config["model"]["control_construction_order"],
        "direct_order": config["model"]["direct_construction_order"],
        "hash_algorithm": "Sorted parameter name/dtype/shape descriptors and raw little-endian tensor bytes",
    }
    _check(record["direct_joint_head_sha256"] == _head_hash(direct.joint_head), f"seed={seed}: direct head hash changed during assembly")
    record["payload_files_sha256"] = {
        "control.safetensors": _sha256(control_path),
        "direct.safetensors": _sha256(direct_path),
        "rng_state.bin": _sha256(rng_path),
    }
    _write_json(package_dir / "initialization.json", record)
    files = _package_file_hashes(package_dir)
    record["files_sha256"] = files
    record["initialization_package_sha256"] = _canonical_hash(files)
    return record


def _load_approved_initialization(config: dict[str, Any], package_dir: Path, arm: str) -> tuple[_DirectJointBase, dict[str, Any], torch.Tensor]:
    record = _read_json(package_dir / "initialization.json")
    seed = int(record["seed"])
    _check(seed in SEEDS, "Initialization seed is invalid")
    expected_files = {"control.safetensors", "direct.safetensors", "rng_state.bin", "initialization.json"}
    _check(set(_package_file_hashes(package_dir)) == expected_files, f"seed={seed}: initialization package files differ")
    for name, expected in record["payload_files_sha256"].items():
        _check(_sha256(package_dir / name) == expected, f"seed={seed}: initialization file changed: {name}")
    model = _new_model(config, arm)
    _load_model_state(model, package_dir / f"{arm}.safetensors")
    _check(_initial_parameter_sha256(model) == record[f"{arm}_initial_parameter_sha256"], f"seed={seed}: approved full initial hash mismatch")
    _check(_subset_hash(model, ("projection.",)) == record["shared_projection_sha256"], f"seed={seed}: approved projection hash mismatch")
    if arm == "control":
        _check(_head_hash(model.offence_head) == record["control_offence_head_sha256"], f"seed={seed}: offence head mismatch")
        _check(_head_hash(model.sanction_head) == record["control_sanction_head_sha256"], f"seed={seed}: sanction head mismatch")
    else:
        _check(_head_hash(model.joint_head) == record["direct_joint_head_sha256"], f"seed={seed}: direct head mismatch")
    files = _package_file_hashes(package_dir)
    record["files_sha256"] = files
    record["initialization_package_sha256"] = _canonical_hash(files)
    rng_state = _load_rng(package_dir / "rng_state.bin")
    _check(hashlib.sha256(_rng_bytes(rng_state)).hexdigest() == record["global_torch_rng_sha256"], f"seed={seed}: RNG state mismatch")
    torch.set_rng_state(rng_state)
    return model, record, rng_state


def _update_dropout_digest(digest: Any, epoch: int, batch: int, mask: torch.Tensor) -> None:
    descriptor = json.dumps({"epoch": epoch, "batch": batch, "shape": list(mask.shape), "dtype": str(mask.dtype)}, separators=(",", ":")).encode("utf-8")
    values = mask.detach().cpu().contiguous().numpy().tobytes(order="C")
    digest.update(len(descriptor).to_bytes(8, "little"))
    digest.update(descriptor)
    digest.update(len(values).to_bytes(8, "little"))
    digest.update(values)


def _masked_direct_loss(logits: torch.Tensor, labels: torch.Tensor, supervised: torch.Tensor) -> torch.Tensor:
    losses = F.cross_entropy(logits, labels.clamp(min=0, max=3), reduction="none")
    if supervised.any():
        return losses[supervised].mean()
    return losses[supervised].sum()


def _audit_manifest(cache: BoundaryCache, path: Path, split: str) -> None:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            value = json.loads(line)
            _check(isinstance(value, dict), f"Manifest row is not an object: {path}")
            records.append(value)
    _check(len(records) == len(cache), f"{split}: manifest/cache action count differs")
    names = _strings(cache["cohort_names"])
    for index, record in enumerate(records):
        location = f"{split} manifest row {index}"
        valid = cache["view_mask"][index]
        views = record.get("views")
        _check(isinstance(views, list), f"{location}: views missing")
        expected = {
            "action_id": str(cache["action_ids"][index]),
            "match_id": str(cache["match_ids"][index]),
            "split": split,
            "cohort": names[int(cache["cohort_codes"][index])],
            "supervision_mask": bool(cache["supervision_mask"][index]),
            "joint_label": int(cache["joint_labels"][index]) if int(cache["joint_labels"][index]) >= 0 else None,
            "historical_label": int(cache["historical_labels"][index]) if int(cache["historical_labels"][index]) >= 0 else None,
            "view_count": int(valid.sum()),
        }
        observed = {key: record.get(key) for key in expected}
        _check(observed == expected, f"{location}: cache metadata mismatch")
        _check([view.get("view_id") for view in views] == _strings(cache["view_ids"][index][valid]), f"{location}: view IDs/order differ")
        candidates = [int(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])]
        _check(record.get("joint_candidate_set") == (candidates if record["cohort"] != "between" else None), f"{location}: candidate set differs")


def _audit_caches(config: dict[str, Any]) -> tuple[BoundaryCache, BoundaryCache, dict[str, Any]]:
    train = load_boundary_cache(config["data"]["train_cache"])
    validation = load_boundary_cache(config["data"]["validation_cache"])
    load_and_validate_cache_provenance(train, "train")
    load_and_validate_cache_provenance(validation, "validation")
    validate_boundary_cache_pair(train, validation)
    _check(train.sha256 == config["data"]["sha256"]["train_cache"] and validation.sha256 == config["data"]["sha256"]["validation_cache"], "Cache changed during loading")
    _check(train.provenance_complete and validation.provenance_complete and not train.smoke_cache and not validation.smoke_cache, "Cache provenance is incomplete or smoke")
    _check(train.provenance_sha256 == config["data"]["sha256"]["train_provenance"] and validation.provenance_sha256 == config["data"]["sha256"]["validation_provenance"], "Cache sidecar hash mismatch")
    _check(train["embeddings"].dtype == np.float32 and validation["embeddings"].dtype == np.float32, "Frozen features must be stored as float32")
    _check(train["embeddings"].shape == (2881, 4, 768) and validation["embeddings"].shape == (410, 4, 768), "Cache shapes differ")
    _check(_nested(train.provenance, "cache_identity", "manifest_sha256") == config["data"]["sha256"]["train_manifest"], "Train manifest provenance differs")
    _check(_nested(validation.provenance, "cache_identity", "manifest_sha256") == config["data"]["sha256"]["validation_manifest"], "Validation manifest provenance differs")
    _audit_manifest(train, Path(config["data"]["train_manifest"]), "train")
    _audit_manifest(validation, Path(config["data"]["validation_manifest"]), "validation")
    targets = build_method_targets(train, "hard")
    fit, calibration = match_disjoint_split(train["match_ids"], int(config["data"]["split_seed"]), float(config["data"]["calibration_fraction"]))
    _check(not set(_strings(train["match_ids"][fit])) & set(_strings(train["match_ids"][calibration])), "Fit/calibration matches overlap")
    _check(match_partition_fingerprint(train["match_ids"], fit) == config["data"]["fit_match_fingerprint"], "Fit partition fingerprint differs")
    _check(match_partition_fingerprint(train["match_ids"], calibration) == config["data"]["calibration_match_fingerprint"], "Calibration partition fingerprint differs")
    fit_counts = _cohort_counts(train, fit)
    calibration_counts = _cohort_counts(train, calibration)
    validation_counts = _cohort_counts(validation)
    _check(fit_counts["actions"] == 2288 and fit_counts["matches"] == 226 and fit_counts["valid_views"] == 5186, "Fit support differs")
    _check(calibration_counts["actions"] == 593 and calibration_counts["matches"] == 56, "Calibration support differs")
    _check(_cohort_counts(train)["matches"] == 282, "Total training match support differs")
    _check(validation_counts["actions"] == 410 and validation_counts["matches"] == 45 and validation_counts["valid_views"] == 968, "Validation support differs")
    expected_validation = config["data"]["expected_counts"]["validation"]
    for cohort in COHORTS:
        _check(validation_counts["cohorts"][cohort]["actions"] == expected_validation[cohort]["actions"], f"Validation {cohort} action support differs")
        _check(validation_counts["cohorts"][cohort]["matches"] == expected_validation[cohort]["matches"], f"Validation {cohort} match support differs")
    clean_validation = _cohort_mask(validation, "clean")
    _check(int(np.sum(clean_validation & (validation["joint_labels"] == 0))) == 34 and int(np.sum(clean_validation & (validation["joint_labels"] > 0))) == 291, "Clean NoOffence/Offence support differs")
    expected_fit_cohorts = config["data"]["expected_counts"]["fit"]["cohorts"]
    _check({name: fit_counts["cohorts"][name]["actions"] for name in COHORTS} == expected_fit_cohorts, "Fit cohort supports differ")
    supervised = fit & targets.supervision_mask
    _check(int(supervised.sum()) == 2214 and int((fit & ~targets.supervision_mask).sum()) == 74, "Fit supervised/Between supports differ")
    _check(int((fit & _cohort_mask(train, "between") & (targets.hard_labels == -1)).sum()) == 74, "Between hard-label mask differs")
    _check(np.all(targets.hard_labels[fit & ~_cohort_mask(train, "between")] >= 0), "Supervised fit row lacks a hard label")
    for severity, label in ((1, 1), (2, 1), (3, 2), (4, 2), (5, 3)):
        manifest_rows = []
        with Path(config["data"]["train_manifest"]).open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("severity") == severity and record.get("offence") == "Offence":
                    manifest_rows.append(str(record["action_id"]))
        if manifest_rows:
            positions = np.asarray([index for index, value in enumerate(_strings(train["action_ids"])) if value in set(manifest_rows)], dtype=np.int64)
            _check(np.all(targets.hard_labels[positions] == label), f"Severity {severity} hard-label mapping differs")
    no_offence = fit & _cohort_mask(train, "clean") & (train["joint_labels"] == 0)
    _check(np.all(targets.hard_labels[no_offence] == 0), "NoOffence hard-label mapping differs")
    split = {
        "split_seed": int(config["data"]["split_seed"]),
        "calibration_fraction": float(config["data"]["calibration_fraction"]),
        "fit_match_overlap_with_calibration": [],
        "fit_match_fingerprint": match_partition_fingerprint(train["match_ids"], fit),
        "calibration_match_fingerprint": match_partition_fingerprint(train["match_ids"], calibration),
        "train": {"fit": fit_counts, "calibration": calibration_counts},
        "validation": validation_counts,
        "fit_gradient_actions": int(supervised.sum()),
        "between_forward_no_gradient_actions": int((fit & ~targets.supervision_mask).sum()),
        "calibration_used_for_training_or_selection": False,
        "train_provenance_complete": True,
        "validation_provenance_complete": True,
        "test_evaluated": False,
    }
    return train, validation, {"fit": fit, "calibration": calibration, "targets": targets, "split": split}


def _nested_manifest_regression() -> dict[str, bool]:
    def rejected(action: Any) -> bool:
        try:
            action()
        except DirectJointError:
            return True
        return False

    with tempfile.TemporaryDirectory(prefix=".direct-joint-manifest-", dir=Path("artifacts").resolve()) as temporary:
        root = Path(temporary)
        nested = root / "nested"
        nested.mkdir()
        (root / "root.txt").write_text("root\n", encoding="utf-8")
        nested_payload = nested / "predictions.csv"
        nested_payload.write_text("action_id,p0\nsynthetic,1.0\n", encoding="utf-8")
        _write_artifact_manifest(nested)
        _write_artifact_manifest(root)
        verified = _verify_artifact_manifest(root)
        nested_name = "nested/artifact_manifest.json"
        _check(nested_name in verified["files"], "Nested manifest is absent from root registry")
        _check(verified["files"][nested_name] == _sha256(nested / "artifact_manifest.json"), "Nested manifest hash is missing or incorrect")
        nested_manifest_bytes = (nested / "artifact_manifest.json").read_bytes()
        (nested / "artifact_manifest.json").write_bytes(nested_manifest_bytes + b" ")
        _check(rejected(lambda: _verify_artifact_manifest(root)), "Nested-manifest tampering was accepted")
        (nested / "artifact_manifest.json").write_bytes(nested_manifest_bytes)
        _verify_artifact_manifest(root)
        payload_bytes = nested_payload.read_bytes()
        nested_payload.write_bytes(payload_bytes + b"tampered\n")
        _check(rejected(lambda: _verify_artifact_manifest(root)), "Nested payload tampering was accepted")
        nested_payload.write_bytes(payload_bytes)
        _verify_artifact_manifest(root)
        nested_payload.unlink()
        _check(rejected(lambda: _verify_artifact_manifest(root)), "Missing nested payload was accepted")
        nested_payload.write_bytes(payload_bytes)
        _verify_artifact_manifest(root)
    _check(not root.exists(), "Temporary nested-manifest fixture was not removed")
    return {
        "nested_manifest_included": True,
        "nested_manifest_hash_verified": True,
        "nested_payload_tampering_rejected": True,
        "missing_nested_payload_rejected": True,
        "temporary_files_removed": True,
    }


def _prediction_roundtrip_regression(validation: BoundaryCache) -> dict[str, Any]:
    joint = None
    for index in range(1, 100):
        offence_logits = torch.tensor([0.013 * index, 0.17 + 0.007 * index], dtype=torch.float32)
        sanction_logits = torch.tensor([0.21 - 0.003 * index, 0.05 * index, 0.31], dtype=torch.float32)
        candidate = joint_probabilities(offence_logits, sanction_logits).numpy().astype(np.float64)
        error = abs(float(candidate.sum(dtype=np.float64)) - 1.0)
        if 0.0 < error <= 1e-6:
            joint = candidate
            break
    _check(joint is not None, "Could not construct a nonzero float32 factorization-rounding fixture")
    probabilities = np.repeat(joint[None, :], len(validation), axis=0).astype(np.float64)

    def rejected(values: np.ndarray) -> bool:
        _write_predictions(path, validation, values)
        try:
            _read_saved_predictions(path, validation)
        except DirectJointError:
            return True
        return False

    with tempfile.TemporaryDirectory(prefix=".direct-joint-predictions-", dir=Path("artifacts").resolve()) as temporary:
        path = Path(temporary) / "predictions.csv"
        _write_predictions(path, validation, probabilities)
        loaded = _read_saved_predictions(path, validation)
        _check(np.array_equal(loaded, probabilities), "Valid float32 factorization round-trip changed saved values")
        beyond = probabilities.copy()
        beyond[:, 0] += 2e-6
        _check(rejected(beyond), "Probability sum error beyond 1e-6 was accepted")
        nonfinite = probabilities.copy()
        nonfinite[:, 0] = np.nan
        _check(rejected(nonfinite), "Non-finite saved probability was accepted")
        outside = probabilities.copy()
        outside[:, 0] = 1.000001
        _check(rejected(outside), "Out-of-range saved probability was accepted")
    _check(not path.parent.exists(), "Temporary prediction fixture was not removed")
    return {
        "valid_float32_factorization_rounding_accepted": True,
        "observed_synthetic_row_sum_absolute_error": error,
        "saved_probabilities_renormalized": False,
        "beyond_1e-6_rejected": True,
        "nonfinite_rejected": True,
        "out_of_range_rejected": True,
        "valid_cache_metadata_only": True,
        "temporary_files_removed": True,
    }


def _safety_gate_schema_regression(validation: BoundaryCache) -> dict[str, Any]:
    runs = {}
    for seed in SEEDS:
        for arm_index, arm in enumerate(ARMS):
            base = np.asarray([0.2 + 0.01 * arm_index, 0.3, 0.3 - 0.01 * arm_index, 0.2], dtype=np.float64)
            probabilities = np.repeat(base[None, :], len(validation), axis=0)
            runs[(arm, seed)] = {"metrics": boundary_metrics(validation, probabilities)}
    safety = _safety_and_decision(runs, {"mean_delta": -1.0, "lower_95": -1.5, "upper_95": -0.5})
    _check(len(safety["gates"]) == 16, "Synthetic safety gate count differs from 16")
    for gate in safety["gates"]:
        for field in ("control", "direct", "delta"):
            value = gate[field]
            _check(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)), f"Safety gate {field} is not a finite scalar")
        _check(type(gate["passed"]) is bool, "Safety gate passed field is not bool")
    recall_paths = {
        "clean_binary_no_offence_recall": ("clean", "binary_offence", "per_class_recall", "No Offence"),
        "clean_joint_no_offence_recall": ("clean", "joint", "per_class_recall", "No Offence"),
        "clean_joint_red_recall": ("clean", "joint", "per_class_recall", "Offence - Red"),
    }
    corrected = 0
    for seed in SEEDS:
        for name, path in recall_paths.items():
            gate = next(item for item in safety["gates"] if item["scope"] == f"seed_{seed}" and item["gate"] == name)
            expected_control = _nested(runs[("control", seed)]["metrics"], *path)
            expected_direct = _nested(runs[("direct", seed)]["metrics"], *path)
            _check(gate["control"] == expected_control, f"{name} seed={seed}: control recall serialization differs")
            _check(gate["direct"] == expected_direct and gate["delta"] == expected_direct - expected_control, f"{name} seed={seed}: direct/delta scalar differs")
            corrected += 1
    _check(corrected == 9, "Nine per-seed recall gates were not checked")
    return {
        "all_16_gates_have_scalar_control_direct_delta_and_bool_passed": True,
        "nine_per_seed_control_fields_equal_selected_control_recalls": True,
        "corrected_recall_gates_checked": corrected,
        "scientific_prediction_outcomes_used": False,
    }


def _run_synthetic_fixtures(validation: BoundaryCache) -> dict[str, Any]:
    nested_manifest = _nested_manifest_regression()
    prediction_roundtrip = _prediction_roundtrip_regression(validation)
    safety_schema = _safety_gate_schema_regression(validation)
    generator = np.random.default_rng(90210)
    embeddings = torch.from_numpy(generator.normal(size=(3, 3, 768)).astype(np.float32))
    view_mask = torch.tensor([[True, True, False], [True, False, False], [True, True, True]])
    labels = torch.tensor([1, -1, 3])
    supervised = torch.tensor([True, False, True])
    set_reproducibility(314159, True)
    control = TwoHeadHardControl().eval()
    direct = DirectFourWayModel(projection=deepcopy(control.projection), joint_head=nn.Linear(128, 4)).eval()
    with torch.inference_mode():
        baseline = direct(embeddings, view_mask).joint_logits
        changed = embeddings.clone()
        changed[~view_mask] = float("nan")
        masked = direct(changed, view_mask).joint_logits
    _check(torch.equal(baseline, masked), "Absent nonfinite views affected masked pooling")
    candidate_nll = []
    for index in range(len(embeddings)):
        if supervised[index]:
            log_probabilities = torch.log_softmax(baseline[index], dim=-1)
            candidate_nll.append(-log_probabilities[labels[index]])
    direct_loss = _masked_direct_loss(baseline, labels, supervised)
    _check(torch.allclose(direct_loss, torch.stack(candidate_nll).mean(), atol=1e-7, rtol=1e-7), "Direct loss differs from singleton candidate NLL")
    with torch.inference_mode():
        control_output = control(embeddings, view_mask)
    coherent_log_probabilities = torch.log(torch.clamp(joint_probabilities(control_output.offence_logits, control_output.sanction_logits), min=1e-30))
    coherent_loss = joint_cross_entropy(control_output.offence_logits, control_output.sanction_logits, labels, supervised)
    coherent_equivalent = -coherent_log_probabilities.gather(1, labels.clamp(min=0).unsqueeze(1)).squeeze(1)[supervised].mean()
    _check(torch.allclose(coherent_loss, coherent_equivalent, atol=1e-7, rtol=1e-7), "Coherent control joint loss equivalence failed")
    between_only = DirectFourWayModel()
    between_only.zero_grad(set_to_none=True)
    between_loss = _masked_direct_loss(between_only(embeddings, view_mask).joint_logits, labels, torch.zeros(3, dtype=torch.bool))
    between_loss.backward()
    _check(all(parameter.grad is not None and torch.count_nonzero(parameter.grad) == 0 for parameter in between_only.parameters()), "Between-only forward produced gradient")
    set_reproducibility(271828, True)
    train_control = TwoHeadHardControl().train()
    control_count_before = train_control._dropout_module().training_mask_count
    state = torch.get_rng_state()
    torch.set_rng_state(state)
    train_control(embeddings, view_mask)
    control_mask = train_control._dropout_module().last_mask
    train_direct = DirectFourWayModel(projection=deepcopy(train_control.projection), joint_head=nn.Linear(128, 4)).train()
    direct_count_before = train_direct._dropout_module().training_mask_count
    torch.set_rng_state(state)
    train_direct(embeddings, view_mask)
    direct_mask = train_direct._dropout_module().last_mask
    _check(control_mask is not None and direct_mask is not None and torch.equal(control_mask, direct_mask), "Paired dropout masks differ")
    _check(train_control._dropout_module().training_mask_count - control_count_before == 1 and train_direct._dropout_module().training_mask_count - direct_count_before == 1, "Training forward did not create exactly one mask")
    left_digest = hashlib.sha256()
    right_digest = hashlib.sha256()
    _update_dropout_digest(left_digest, 1, 0, control_mask)
    _update_dropout_digest(right_digest, 1, 0, direct_mask)
    _check(left_digest.hexdigest() == right_digest.hexdigest(), "Dropout fingerprints differ")
    eval_state = torch.get_rng_state()
    with torch.inference_mode():
        direct.eval()(embeddings, view_mask)
    _check(torch.equal(eval_state, torch.get_rng_state()), "Evaluation consumed global RNG")
    return {
        "status": "passed",
        "masked_pooling_absent_nonfinite": True,
        "direct_loss_singleton_candidate_equivalence": True,
        "coherent_direct_joint_loss_equivalence": True,
        "between_zero_gradient": True,
        "one_actual_dropout_mask_per_training_forward": True,
        "paired_dropout_mask_and_fingerprint": True,
        "eval_rng_unchanged": True,
        "nested_artifact_manifest_regression": nested_manifest,
        "prediction_reader_writer_regression": prediction_roundtrip,
        "safety_gate_schema_regression": safety_schema,
        "scientific_prediction_outcomes_used": False,
    }


def _new_audit_dir(config: dict[str, Any]) -> Path:
    root = Path(config["audit"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-direct-joint-audit-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    return output


def audit_direct_joint(config_path: str | Path) -> tuple[Path, bool]:
    config = load_direct_joint_config(config_path)
    output = _new_audit_dir(config)
    source = _implementation_source(config)
    environment = _environment_record()
    audit: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "config_path": config["config_path"],
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "environment_sha256": environment["environment_sha256"],
        "input_hashes": {},
        "input_hashes_sha256": None,
        "initialization_packages": {},
        "initialization_hashes_sha256": None,
        "scope": {"validation_only": True, "cpu_only": True, "test_evaluated": False, "calibration_used": False, "outcomes_computed": False},
        "outcomes_computed": False,
        "training_performed": False,
        "validation_selection_performed": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "failures": [],
    }
    audit_source: dict[str, Any] = {"format_version": 1, "status": "INVALID", "implementation": source, "split": None, "synthetic_fixtures": None, "outcomes_computed": False}
    try:
        registry = _preflight_inputs(config)
        audit["input_hashes"] = registry
        audit["input_hashes_sha256"] = _canonical_hash(registry)
        _, validation, cache_audit = _audit_caches(config)
        audit_source["split"] = cache_audit["split"]
        audit_source["synthetic_fixtures"] = _run_synthetic_fixtures(validation)
        packages = {}
        for seed in SEEDS:
            package_dir = output / "initialization" / f"seed-{seed}"
            record = _construct_initialization(config, seed, package_dir)
            packages[str(seed)] = {
                "path": str(package_dir),
                "initialization_package_sha256": record["initialization_package_sha256"],
                "files_sha256": record["files_sha256"],
                "control_initial_parameter_sha256": record["control_initial_parameter_sha256"],
                "direct_initial_parameter_sha256": record["direct_initial_parameter_sha256"],
                "shared_projection_sha256": record["shared_projection_sha256"],
                "global_torch_rng_sha256": record["global_torch_rng_sha256"],
            }
        audit["initialization_packages"] = packages
        audit["initialization_hashes_sha256"] = _canonical_hash(packages)
        for name, record in registry.items():
            _check(_sha256(record["path"]) == record["sha256"], f"Input changed during audit: {name}")
        audit.update({
            "status": "passed",
            "checks": {
                "all_six_input_hashes_match": True,
                "manifest_cache_alignment": True,
                "fit_calibration_train_validation_match_disjoint": True,
                "hard_label_mapping_and_between_mask": True,
                "planned_36_batches_and_1080_supervised_updates_per_arm": True,
                "synthetic_fixtures_passed": True,
                "three_initialization_packages_saved": True,
                "test_evaluated": False,
            },
        })
        audit_source["status"] = "passed"
    except Exception as error:
        audit["failures"] = [f"{type(error).__name__}: {error}"]
        audit_source["status"] = "INVALID"
        audit_source["failure"] = audit["failures"][0]
    audit["completed_at"] = _timestamp()
    _write_json(output / "audit_source.json", audit_source)
    _write_json(output / "environment.json", environment)
    _write_json(output / "audit.json", audit)
    _write_artifact_manifest(output)
    return output, audit["status"] == "passed"


def _verify_audit(config: dict[str, Any], audit_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(audit_dir).expanduser().resolve()
    _check(path.is_dir(), f"Audit directory does not exist: {path}")
    audit = _read_json(path / "audit.json")
    _verify_artifact_manifest(path)
    _check(audit.get("status") == "passed" and audit.get("outcomes_computed") is False, "A passed pre-outcome audit is required")
    _check(audit.get("training_performed") is False and audit.get("validation_selection_performed") is False, "Audit contains forbidden training/selection state")
    for key in ("config_file_sha256", "canonical_config_sha256"):
        _check(audit.get(key) == config[key], f"Audit {key} differs from current config")
    source = _implementation_source(config)
    _check(audit.get("implementation_source_sha256") == source["source_sha256"], "Implementation changed after audit")
    environment = _environment_record()
    _check(audit.get("environment_sha256") == environment["environment_sha256"], "CPU environment differs from audited environment")
    registry = _preflight_inputs(config)
    _check(audit.get("input_hashes") == registry and audit.get("input_hashes_sha256") == _canonical_hash(registry), "Scientific inputs differ from audit")
    packages = audit.get("initialization_packages")
    _check(isinstance(packages, dict) and set(packages) == {str(seed) for seed in SEEDS}, "Audit initialization packages are incomplete")
    for seed in SEEDS:
        package = packages[str(seed)]
        package_dir = Path(package["path"])
        _check(package_dir.parent.parent == path and package_dir.name == f"seed-{seed}", f"seed={seed}: initialization package is outside audit")
        files = _package_file_hashes(package_dir)
        _check(files == package["files_sha256"], f"seed={seed}: initialization package files changed")
        _check(_canonical_hash(files) == package["initialization_package_sha256"], f"seed={seed}: initialization package hash changed")
    _check(audit.get("initialization_hashes_sha256") == _canonical_hash(packages), "Combined initialization hash is invalid")
    bindings = {
        "config_file_sha256": config["config_file_sha256"],
        "canonical_config_sha256": config["canonical_config_sha256"],
        "implementation_source_sha256": source["source_sha256"],
        "input_hashes_sha256": audit["input_hashes_sha256"],
        "environment_sha256": audit["environment_sha256"],
        "initialization_hashes_sha256": audit["initialization_hashes_sha256"],
        "audit_json_sha256": _sha256(path / "audit.json"),
        "audit_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json"),
    }
    return path, audit, bindings


def smoke_direct_joint(config_path: str | Path, audit_dir: str | Path) -> tuple[Path, bool]:
    config = load_direct_joint_config(config_path)
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    root = Path(config["smoke"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    output = root / f"boundaryvar-direct-joint-smoke-{new_run_id()}"
    output.mkdir(parents=False, exist_ok=False)
    environment = _environment_record()
    smoke: dict[str, Any] = {
        "format_version": 1,
        "experiment_id": config["experiment"]["id"],
        "status": "INVALID",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "pipeline_validation_only": True,
        "smoke": True,
        "test_evaluated": False,
        "outcomes_computed": False,
        "scientific_outputs_written": False,
        "contrasts_computed": False,
        "bootstrap_performed": False,
        "audit_dir": str(audit_path),
        **bindings,
        "fixtures": None,
        "pairs": [],
        "failures": [],
    }
    try:
        _, validation, _ = _audit_caches(config)
        smoke["fixtures"] = _run_synthetic_fixtures(validation)
        generator = np.random.default_rng(777)
        embeddings = torch.from_numpy(generator.normal(size=(2, 3, 768)).astype(np.float32))
        view_mask = torch.tensor([[True, True, False], [True, True, True]])
        prediction_rows = []
        for seed in SEEDS:
            package_dir = Path(audit["initialization_packages"][str(seed)]["path"])
            pair = {"seed": seed, "arms": {}, "batch_order_match": False, "dropout_fingerprint_match": False}
            batch_digests = []
            dropout_digests = []
            for arm in ARMS:
                model, initial, _ = _load_approved_initialization(config, package_dir, arm)
                model.eval()
                with torch.inference_mode():
                    before = _output_probabilities(model, model(embeddings, view_mask)).numpy().astype(np.float64)
                roundtrip = output / "roundtrip" / f"seed-{seed}" / f"{arm}.safetensors"
                roundtrip.parent.mkdir(parents=True, exist_ok=True)
                _save_model(model, roundtrip)
                reloaded = _new_model(config, arm)
                _load_model_state(reloaded, roundtrip)
                reloaded.eval()
                with torch.inference_mode():
                    after = _output_probabilities(reloaded, reloaded(embeddings, view_mask)).numpy().astype(np.float64)
                error = float(np.max(np.abs(before - after)))
                _check(error == 0.0 and np.isfinite(after).all(), f"seed={seed} {arm}: smoke save/reload failed")
                _check(_initial_parameter_sha256(reloaded) == initial[f"{arm}_initial_parameter_sha256"], f"seed={seed} {arm}: roundtrip initial hash differs")
                for action in range(len(embeddings)):
                    prediction_rows.append({
                        "pipeline_validation_only": True,
                        "scientific_action": False,
                        "seed": seed,
                        "arm": arm,
                        "synthetic_action_id": f"smoke-{action}",
                        **{f"p{index}": float(after[action, index]) for index in range(4)},
                    })
                set_reproducibility(seed, True)
                model, _, _ = _load_approved_initialization(config, package_dir, arm)
                model.train()
                model(embeddings, view_mask)
                mask = model._dropout_module().last_mask
                _check(mask is not None and model._dropout_module().training_mask_count == 1, "Smoke dropout mask missing")
                dropout_digest = hashlib.sha256()
                _update_dropout_digest(dropout_digest, 1, 0, mask)
                dropout_digests.append(dropout_digest.hexdigest())
                batch_digest = hashlib.sha256()
                _update_batch_order_digest(batch_digest, 1, 0, np.asarray(["smoke-0", "smoke-1"]))
                batch_digests.append(batch_digest.hexdigest())
                pair["arms"][arm] = {"roundtrip_probability_max_absolute_error": error, "roundtrip_file_sha256": _sha256(roundtrip)}
            pair["batch_order_match"] = batch_digests[0] == batch_digests[1]
            pair["dropout_fingerprint_match"] = dropout_digests[0] == dropout_digests[1]
            _check(pair["batch_order_match"] and pair["dropout_fingerprint_match"], f"seed={seed}: smoke pair fingerprints differ")
            smoke["pairs"].append(pair)
        _write_csv(output / "smoke_predictions.csv", list(prediction_rows[0]), prediction_rows)
        smoke["status"] = "passed"
    except Exception as error:
        smoke["failures"] = [f"{type(error).__name__}: {error}"]
    smoke["completed_at"] = _timestamp()
    _write_json(output / "smoke_source.json", {"implementation": _implementation_source(config), "pipeline_validation_only": True, "outcomes_computed": False})
    _write_json(output / "environment.json", environment)
    _write_json(output / "smoke.json", smoke)
    _write_artifact_manifest(output)
    return output, smoke["status"] == "passed"


def _verify_smoke(config: dict[str, Any], audit_path: Path, audit_bindings: dict[str, str], smoke_dir: str | Path) -> tuple[Path, dict[str, Any], dict[str, str]]:
    path = Path(smoke_dir).expanduser().resolve()
    _check(path.is_dir() and path != audit_path and path not in audit_path.parents, "Smoke must be separate from audit")
    smoke = _read_json(path / "smoke.json")
    _verify_artifact_manifest(path)
    _check(smoke.get("status") == "passed" and smoke.get("pipeline_validation_only") is True and smoke.get("smoke") is True, "A passed pipeline-only smoke is required")
    _check(smoke.get("outcomes_computed") is False and smoke.get("scientific_outputs_written") is False and smoke.get("contrasts_computed") is False, "Smoke contains forbidden outcomes")
    _check(smoke.get("test_evaluated") is False, "Smoke test lock failed")
    for key, expected in audit_bindings.items():
        _check(smoke.get(key) == expected, f"Smoke audit binding differs: {key}")
    _check(len(smoke.get("pairs", [])) == 3 and all(pair.get("batch_order_match") and pair.get("dropout_fingerprint_match") for pair in smoke["pairs"]), "Smoke pairing checks are incomplete")
    bindings = {"smoke_json_sha256": _sha256(path / "smoke.json"), "smoke_artifact_manifest_sha256": _sha256(path / "artifact_manifest.json")}
    return path, smoke, bindings


def _verify_approval(
    config: dict[str, Any],
    audit_dir: str | Path,
    smoke_dir: str | Path,
    approval_path: str | Path,
) -> dict[str, Any]:
    audit_path, audit, bindings = _verify_audit(config, audit_dir)
    smoke_path, smoke, smoke_bindings = _verify_smoke(config, audit_path, bindings, smoke_dir)
    bindings.update(smoke_bindings)
    approval_file = Path(approval_path).expanduser().resolve()
    _check(approval_file.is_file(), "Independent approval JSON is required")
    _check(approval_file.parent not in {audit_path, smoke_path} and audit_path not in approval_file.parents and smoke_path not in approval_file.parents, "Approval must be outside audit and smoke directories")
    approval = _read_json(approval_file)
    required = {"status", "reviewer", *bindings}
    _check(required <= set(approval), "Approval lacks required status/reviewer/hash bindings")
    _check(approval["status"] == "approved" and isinstance(approval["reviewer"], str) and bool(approval["reviewer"].strip()), "Approval status or reviewer is invalid")
    for key, expected in bindings.items():
        _check(approval[key] == expected, f"Approval binding mismatch: {key}")
    return {
        "audit_path": audit_path,
        "audit": audit,
        "smoke_path": smoke_path,
        "smoke": smoke,
        "approval_path": approval_file,
        "approval": approval,
        "approval_sha256": _sha256(approval_file),
        "bindings": bindings,
    }


def predict_direct_cache(model: _DirectJointBase, cache: BoundaryCache, batch_size: int = 64) -> np.ndarray:
    model.eval()
    before = torch.get_rng_state()
    output = []
    with torch.inference_mode():
        for start in range(0, len(cache), batch_size):
            embeddings = torch.from_numpy(cache["embeddings"][start : start + batch_size]).float()
            mask = torch.from_numpy(cache["view_mask"][start : start + batch_size])
            probabilities = _output_probabilities(model, model(embeddings, mask))
            _check(torch.isfinite(probabilities).all(), "Non-finite evaluation probabilities")
            output.append(probabilities.numpy().astype(np.float64))
    _check(torch.equal(before, torch.get_rng_state()), "Evaluation consumed global RNG")
    result = np.concatenate(output).astype(np.float64, copy=False)
    _check(np.isfinite(result).all() and ((result >= 0.0) & (result <= 1.0)).all(), "Invalid exported probabilities")
    _check(np.all(np.abs(result.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-6), "Exported probabilities do not sum to one")
    return result


def _write_predictions(path: Path, cache: BoundaryCache, probabilities: np.ndarray) -> None:
    names = _strings(cache["cohort_names"])
    rows = []
    for index in range(len(cache)):
        cohort = names[int(cache["cohort_codes"][index])]
        valid = cache["view_mask"][index]
        eligible = cohort != "between" and bool(cache["supervision_mask"][index]) and bool(cache["joint_candidate_mask"][index].any())
        mass = float(np.sum(probabilities[index] * cache["joint_candidate_mask"][index], dtype=np.float64)) if eligible else None
        rows.append({
            "action_id": str(cache["action_ids"][index]),
            "match_id": str(cache["match_ids"][index]),
            "cohort": cohort,
            "supervision_mask": bool(cache["supervision_mask"][index]),
            "joint_label": int(cache["joint_labels"][index]),
            "historical_label": int(cache["historical_labels"][index]),
            "view_count": int(valid.sum()),
            "view_ids": json.dumps(_strings(cache["view_ids"][index][valid])),
            "p_no_offence": float(probabilities[index, 0]),
            "p_offence_no_card": float(probabilities[index, 1]),
            "p_offence_yellow": float(probabilities[index, 2]),
            "p_offence_red": float(probabilities[index, 3]),
            "candidate_set": ";".join(str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])) if eligible else "",
            "candidate_nll": -math.log(max(mass, 1e-12)) if mass is not None else None,
            "out_of_set_error": float(not bool(cache["joint_candidate_mask"][index, int(probabilities[index].argmax())])) if eligible else None,
            "out_of_set_probability_mass": 1.0 - mass if mass is not None else None,
        })
    _write_csv(path, list(rows[0]), rows)


def _train_arm(
    config: dict[str, Any],
    train: BoundaryCache,
    validation: BoundaryCache,
    cache_audit: dict[str, Any],
    package_dir: Path,
    arm: str,
    seed: int,
    run_dir: Path,
    approval: dict[str, Any],
) -> dict[str, Any]:
    _check(arm in ARMS and seed in SEEDS, "Invalid arm or seed")
    run_dir.mkdir(parents=True, exist_ok=False)
    set_reproducibility(seed, True)
    model, initial, _ = _load_approved_initialization(config, package_dir, arm)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
        betas=tuple(float(value) for value in config["training"]["betas"]),
        eps=float(config["training"]["epsilon"]),
    )
    targets = cache_audit["targets"]
    fit = cache_audit["fit"]
    fit_indices = np.flatnonzero(fit)
    generator = torch.Generator().manual_seed(seed)
    best_nll = float("inf")
    best_epoch = None
    final_metrics = None
    final_probabilities = None
    history = []
    batch_order_digest = hashlib.sha256()
    dropout_digest = hashlib.sha256()
    updates = 0
    for epoch in range(1, 31):
        model.train()
        permutation = torch.randperm(len(fit_indices), generator=generator).numpy()
        epoch_updates = 0
        loss_total = 0.0
        supervised_total = 0
        for start in range(0, len(fit_indices), 64):
            batch = start // 64
            indices = fit_indices[permutation[start : start + 64]]
            _check(len(indices) > 0, "Empty training batch")
            _update_batch_order_digest(batch_order_digest, epoch, batch, train["action_ids"][indices])
            supervised_np = targets.supervision_mask[indices]
            _check(supervised_np.any(), f"seed={seed} {arm}: batch has no supervised action")
            embeddings = torch.from_numpy(train["embeddings"][indices]).float()
            view_mask = torch.from_numpy(train["view_mask"][indices])
            labels = torch.from_numpy(targets.hard_labels[indices])
            supervised = torch.from_numpy(supervised_np)
            optimizer.zero_grad(set_to_none=True)
            output = model(embeddings, view_mask)
            mask = model._dropout_module().last_mask
            _check(mask is not None, "Training forward lacks an actual dropout mask")
            _update_dropout_digest(dropout_digest, epoch, batch, mask)
            if arm == "control":
                loss = joint_cross_entropy(output.offence_logits, output.sanction_logits, labels, supervised)
            else:
                loss = _masked_direct_loss(output.joint_logits, labels, supervised)
            _check(torch.isfinite(loss), f"seed={seed} {arm}: non-finite loss")
            loss.backward()
            for parameter in model.parameters():
                _check(parameter.grad is not None and torch.isfinite(parameter.grad).all(), f"seed={seed} {arm}: missing/non-finite gradient")
            optimizer.step()
            for parameter in model.parameters():
                _check(torch.isfinite(parameter).all(), f"seed={seed} {arm}: non-finite parameter")
            updates += 1
            epoch_updates += 1
            count = int(supervised.sum())
            loss_total += float(loss.detach()) * count
            supervised_total += count
        _check(epoch_updates == 36, f"seed={seed} {arm}: epoch updates differ from 36")
        probabilities = predict_direct_cache(model, validation, 64)
        metrics = boundary_metrics(validation, probabilities)
        selection_nll = metrics["validation_severity_2_joint_candidate_nll"]
        _check(selection_nll is not None and math.isfinite(selection_nll), "Selection NLL is undefined or non-finite")
        history.append({"epoch": epoch, "train_loss": loss_total / supervised_total, "train_supervised_actions": supervised_total, "train_updates": epoch_updates, "validation": metrics})
        _write_json(run_dir / "history.json", {"arm": arm, "seed": seed, "epochs": history})
        if selection_nll < best_nll:
            best_nll = selection_nll
            best_epoch = epoch
            _save_model(model, run_dir / "best.safetensors")
        final_metrics = metrics
        final_probabilities = probabilities
    _check(updates == 1080 and model._dropout_module().training_mask_count == 1080, f"seed={seed} {arm}: observed updates/masks differ from 1080")
    _check(best_epoch is not None and final_metrics is not None and final_probabilities is not None, "Training did not produce selected/final artifacts")
    _save_model(model, run_dir / "final.safetensors")
    _write_json(run_dir / "final_metrics.json", final_metrics)
    _write_predictions(run_dir / "final_predictions.csv", validation, final_probabilities)
    _load_model_state(model, run_dir / "best.safetensors")
    best_probabilities = predict_direct_cache(model, validation, 64)
    best_metrics = boundary_metrics(validation, best_probabilities)
    _check(abs(best_metrics["validation_severity_2_joint_candidate_nll"] - best_nll) <= 1e-12, "Selected checkpoint reload did not reproduce selection NLL")
    _write_json(run_dir / "best_metrics.json", best_metrics)
    _write_predictions(run_dir / "predictions.csv", validation, best_probabilities)
    training_provenance = {
        "initial_parameter_sha256": initial[f"{arm}_initial_parameter_sha256"],
        "shared_projection_sha256": initial["shared_projection_sha256"],
        "global_torch_rng_sha256": initial["global_torch_rng_sha256"],
        "initialization_package_sha256": initial["initialization_package_sha256"],
        "batch_order_fingerprint": batch_order_digest.hexdigest(),
        "dropout_mask_fingerprint": dropout_digest.hexdigest(),
        "batch_order_epochs": 30,
        "batch_size": 64,
        "fit_action_count": 2288,
        "fit_supervised_actions_per_epoch": 2214,
        "planned_batches_per_epoch": 36,
        "observed_batches_per_epoch": 36,
        "planned_updates": 1080,
        "observed_updates": updates,
        "observed_training_dropout_masks": model._dropout_module().training_mask_count,
        "additional_rng_consumption": False,
        "eval_rng_consumption": False,
        "mask_fingerprint_algorithm": "SHA256 over length-prefixed epoch/batch/shape/dtype JSON and actual float32 mask bytes for every training forward",
    }
    metadata = {"format_version": 1, "checkpoint": "best.safetensors", "checkpoint_format": "safetensors", "arm": arm, "selection": "strict minimum raw validation severity-2 candidate NLL; earliest ties", **model.portable_metadata()}
    source = _implementation_source(config)
    source.update({"train_cache": _cache_provenance(train), "validation_cache": _cache_provenance(validation), "initialization_package": str(package_dir)})
    _write_yaml(run_dir / "resolved_config.yaml", config)
    _write_json(run_dir / "environment.json", _environment_record())
    _write_json(run_dir / "split_summary.json", cache_audit["split"])
    _write_json(run_dir / "source.json", source)
    _write_json(run_dir / "model_metadata.json", metadata)
    _write_json(run_dir / "training_provenance.json", training_provenance)
    record = {
        "format_version": 1,
        "run_id": f"{run_dir.parent.parent.name}-seed-{seed}-{arm}",
        "experiment": config["experiment"]["id"],
        "arm": arm,
        "seed": seed,
        "split_seed": int(config["data"]["split_seed"]),
        "status": "completed",
        "smoke": False,
        "pipeline_validation_only": False,
        "test_evaluated": False,
        "best_epoch": best_epoch,
        "best_checkpoint": "best.safetensors",
        "best_checkpoint_restored": True,
        "final_epoch": 30,
        "final_checkpoint": "final.safetensors",
        "selection_nll_at_selection": best_nll,
        "training_provenance": training_provenance,
        "source": source_provenance(config),
        "caches": {"train": _cache_provenance(train), "validation": _cache_provenance(validation)},
        "split_summary": cache_audit["split"],
        "metrics": {"best": best_metrics, "final": final_metrics},
        "initialization": initial,
        "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
        "cross_arm_contrasts_computed": False,
        "bootstrap_performed": False,
        "artifacts": {name: name for name in RUN_FILENAMES if name != "artifact_manifest.json"},
    }
    _write_json(run_dir / "run.json", record)
    _write_artifact_manifest(run_dir)
    return record


def run_direct_joint(config_path: str | Path, audit_dir: str | Path, smoke_dir: str | Path, approval_path: str | Path) -> Path:
    config = load_direct_joint_config(config_path)
    approval = _verify_approval(config, audit_dir, smoke_dir, approval_path)
    train, validation, cache_audit = _audit_caches(config)
    root = Path(config["training"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    study = root / f"boundaryvar-direct-joint-study-{new_run_id()}"
    study.mkdir(parents=False, exist_ok=False)
    source = _implementation_source(config)
    _write_yaml(study / "resolved_config.yaml", config)
    _write_json(study / "environment.json", _environment_record())
    _write_json(study / "source.json", source)
    _write_json(study / "approval.json", {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "record": approval["approval"]})
    manifest: dict[str, Any] = {
        "format_version": 1,
        "study_id": study.name,
        "study_dir": str(study),
        "status": "running",
        "started_at": _timestamp(),
        "completed_at": None,
        "experiment": config["experiment"],
        "arms": list(ARMS),
        "seeds": list(SEEDS),
        "execution": "control then direct for seeds 42, 43, 44",
        "test_evaluated": False,
        "smoke": False,
        "pipeline_validation_only": False,
        "training_complete": False,
        "pairing_complete": False,
        "cross_arm_outcomes_computed": False,
        "bootstrap_performed": False,
        "config": {"path": config["config_path"], "file_sha256": config["config_file_sha256"], "canonical_sha256": config["canonical_config_sha256"]},
        "input_hashes": approval["audit"]["input_hashes"],
        "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
        "audit_dir": str(approval["audit_path"]),
        "smoke_dir": str(approval["smoke_path"]),
        "runs": [{"seed": seed, "arm": arm, "status": "pending", "run_dir": None, "error": None} for seed in SEEDS for arm in ARMS],
    }
    _write_json(study / "study_manifest.json", manifest)
    try:
        for seed in SEEDS:
            pair_records = {}
            for arm in ARMS:
                entry = next(item for item in manifest["runs"] if item["seed"] == seed and item["arm"] == arm)
                entry["status"] = "running"
                _write_json(study / "study_manifest.json", manifest)
                run_dir = study / f"seed-{seed}" / arm
                record = _train_arm(
                    config,
                    train,
                    validation,
                    cache_audit,
                    Path(approval["audit"]["initialization_packages"][str(seed)]["path"]),
                    arm,
                    seed,
                    run_dir,
                    approval,
                )
                pair_records[arm] = record
                entry.update({"status": "completed", "run_dir": str(run_dir), "run_id": record["run_id"], "best_epoch": record["best_epoch"]})
                _write_json(study / "study_manifest.json", manifest)
            control = pair_records["control"]["training_provenance"]
            direct = pair_records["direct"]["training_provenance"]
            for key in ("shared_projection_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
                _check(control[key] == direct[key], f"seed={seed}: within-pair {key} differs")
            _check(control["observed_updates"] == direct["observed_updates"] == 1080, f"seed={seed}: incomplete pair")
        manifest["status"] = "completed"
        manifest["training_complete"] = True
        manifest["pairing_complete"] = True
        manifest["completed_at"] = _timestamp()
        _write_json(study / "study_manifest.json", manifest)
        _write_artifact_manifest(study)
    except Exception as error:
        manifest["status"] = "INVALID"
        manifest["completed_at"] = _timestamp()
        manifest["error"] = f"{type(error).__name__}: {error}"
        _write_json(study / "study_manifest.json", manifest)
        raise
    return study


def _finite_text(value: Any, name: str) -> float:
    _check(isinstance(value, str) and value.strip() != "", f"Missing {name}")
    try:
        result = float(value)
    except ValueError as error:
        raise DirectJointError(f"{name} must be numeric") from error
    _check(math.isfinite(result), f"{name} must be finite")
    return result


def _read_saved_predictions(path: Path, cache: BoundaryCache) -> np.ndarray:
    _check(path.is_file(), f"Saved predictions are missing: {path}")
    probabilities = np.empty((len(cache), 4), dtype=np.float64)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"action_id", "match_id", "cohort", "supervision_mask", "joint_label", "historical_label", "view_count", "view_ids", "candidate_set", "p_no_offence", "p_offence_no_card", "p_offence_yellow", "p_offence_red"}
        _check(reader.fieldnames is not None and not (required - set(reader.fieldnames)), f"Saved predictions lack required columns: {path}")
        rows = list(reader)
    _check(len(rows) == len(cache), f"Saved prediction support differs: {path}")
    names = _strings(cache["cohort_names"])
    columns = ("p_no_offence", "p_offence_no_card", "p_offence_yellow", "p_offence_red")
    for index, raw in enumerate(rows):
        location = f"{path} row {index}"
        valid = cache["view_mask"][index]
        expected = {
            "action_id": str(cache["action_ids"][index]),
            "match_id": str(cache["match_ids"][index]),
            "cohort": names[int(cache["cohort_codes"][index])],
            "supervision_mask": str(bool(cache["supervision_mask"][index])),
            "joint_label": str(int(cache["joint_labels"][index])),
            "historical_label": str(int(cache["historical_labels"][index])),
            "view_count": str(int(valid.sum())),
            "view_ids": json.dumps(_strings(cache["view_ids"][index][valid])),
        }
        _check({key: raw[key] for key in expected} == expected, f"Prediction/cache metadata mismatch at {location}")
        vector = np.asarray([_finite_text(raw[column], column) for column in columns], dtype=np.float64)
        _check(((vector >= 0.0) & (vector <= 1.0)).all(), f"Probability outside [0,1] at {location}")
        _check(abs(float(vector.sum(dtype=np.float64)) - 1.0) <= 1e-6, f"Probability sum differs at {location}")
        probabilities[index] = vector
        eligible = raw["cohort"] != "between"
        expected_candidates = ";".join(str(value) for value in np.flatnonzero(cache["joint_candidate_mask"][index])) if eligible else ""
        _check(raw["candidate_set"] == expected_candidates, f"Candidate set differs at {location}")
    return probabilities


def _compare_records(saved: Any, observed: Any, tolerance: float = 1e-12, path: str = "metrics") -> float:
    if isinstance(saved, dict):
        _check(isinstance(observed, dict) and set(saved) == set(observed), f"Record keys differ at {path}")
        return max((_compare_records(saved[key], observed[key], tolerance, f"{path}.{key}") for key in saved), default=0.0)
    if isinstance(saved, list):
        _check(isinstance(observed, list) and len(saved) == len(observed), f"Record list differs at {path}")
        return max((_compare_records(left, right, tolerance, f"{path}[{index}]") for index, (left, right) in enumerate(zip(saved, observed, strict=True))), default=0.0)
    if saved is None or isinstance(saved, (str, bool)):
        _check(saved == observed and type(saved) is type(observed), f"Record value differs at {path}")
        return 0.0
    if isinstance(saved, (int, float)):
        _check(isinstance(observed, (int, float)) and not isinstance(observed, bool), f"Record is nonnumeric at {path}")
        error = abs(float(saved) - float(observed))
        _check(math.isfinite(error) and error <= tolerance, f"Record differs beyond {tolerance} at {path}")
        return error
    raise DirectJointError(f"Unsupported record type at {path}: {type(saved).__name__}")


def _clean_probability_quality(cache: BoundaryCache, probabilities: np.ndarray) -> dict[str, Any]:
    clean = _cohort_mask(cache, "clean")
    labels = cache["joint_labels"][clean]
    values = probabilities[clean]
    predictions = values.argmax(axis=1)
    confidence = values.max(axis=1)
    correct = predictions == labels
    nll = -np.log(np.clip(values[np.arange(len(values)), labels], 1e-12, 1.0))
    one_hot = np.eye(4, dtype=np.float64)[labels]
    brier = np.sum((values - one_hot) ** 2, axis=1, dtype=np.float64)
    bins = []
    ece = 0.0
    mce = 0.0
    edges = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    bin_index = np.minimum(np.searchsorted(edges, confidence, side="right") - 1, 9)
    bin_index = np.maximum(bin_index, 0)
    for index in range(10):
        selected = bin_index == index
        support = int(selected.sum())
        mean_confidence = float(confidence[selected].mean(dtype=np.float64)) if support else None
        accuracy = float(correct[selected].mean(dtype=np.float64)) if support else None
        gap = abs(mean_confidence - accuracy) if support else None
        if support:
            ece += support / len(values) * float(gap)
            mce = max(mce, float(gap))
        bins.append({"bin": index, "lower": float(edges[index]), "upper": float(edges[index + 1]), "support": support, "mean_confidence": mean_confidence, "accuracy": accuracy, "absolute_gap": gap})
    return {
        "support": int(len(values)),
        "joint_nll": float(nll.mean(dtype=np.float64)),
        "multiclass_brier": float(brier.mean(dtype=np.float64)),
        "raw_10bin_ece": float(ece),
        "raw_10bin_mce": float(mce),
        "bins": bins,
    }


def _load_complete_run(
    config: dict[str, Any],
    study: Path,
    entry: dict[str, Any],
    validation: BoundaryCache,
    approval: dict[str, Any],
) -> dict[str, Any]:
    arm, seed = entry.get("arm"), entry.get("seed")
    _check(arm in ARMS and seed in SEEDS and entry.get("status") == "completed", "Study contains an incomplete run")
    run_dir = Path(entry.get("run_dir", ""))
    _check(run_dir == study / f"seed-{seed}" / arm and run_dir.is_dir(), f"seed={seed} {arm}: run path differs")
    _verify_artifact_manifest(run_dir)
    record = _read_json(run_dir / "run.json")
    _check(record.get("status") == "completed" and record.get("arm") == arm and record.get("seed") == seed, f"seed={seed} {arm}: run identity/status mismatch")
    _check(record.get("smoke") is False and record.get("pipeline_validation_only") is False and record.get("test_evaluated") is False, f"seed={seed} {arm}: run scope lock failed")
    _check(record.get("best_checkpoint_restored") is True and record.get("best_checkpoint") == "best.safetensors", f"seed={seed} {arm}: best checkpoint was not restored")
    _check(record.get("cross_arm_contrasts_computed") is False and record.get("bootstrap_performed") is False, f"seed={seed} {arm}: run contains forbidden contrasts")
    _check(record.get("source") == {"source_config": config["config_path"], "config_sha256": config["config_file_sha256"], "code_revision": _implementation_source(config)["code_revision"]}, f"seed={seed} {arm}: source provenance differs")
    _check(record.get("approval", {}).get("sha256") == approval["approval_sha256"], f"seed={seed} {arm}: approval differs")
    _check(record.get("split_summary") == _read_json(run_dir / "split_summary.json"), f"seed={seed} {arm}: split records differ")
    _check(_nested(record, "caches", "validation", "sha256") == config["data"]["sha256"]["validation_cache"], f"seed={seed} {arm}: validation cache differs")
    provenance = _read_json(run_dir / "training_provenance.json")
    _check(record.get("training_provenance") == provenance, f"seed={seed} {arm}: training provenance differs")
    _check(provenance.get("planned_updates") == provenance.get("observed_updates") == 1080 and provenance.get("observed_training_dropout_masks") == 1080, f"seed={seed} {arm}: incomplete updates/masks")
    initial = record.get("initialization")
    approved = approval["audit"]["initialization_packages"][str(seed)]
    _check(initial.get("initialization_package_sha256") == approved["initialization_package_sha256"], f"seed={seed} {arm}: initialization package differs")
    _check(initial.get("shared_projection_sha256") == approved["shared_projection_sha256"] and initial.get("global_torch_rng_sha256") == approved["global_torch_rng_sha256"], f"seed={seed} {arm}: projection/RNG differs")
    _check(initial.get(f"{arm}_initial_parameter_sha256") == approved[f"{arm}_initial_parameter_sha256"], f"seed={seed} {arm}: initial full hash differs")
    saved = _read_saved_predictions(run_dir / "predictions.csv", validation)
    saved_metrics = boundary_metrics(validation, saved)
    best_metrics = _read_json(run_dir / "best_metrics.json")
    _compare_records(best_metrics, saved_metrics)
    _compare_records(_nested(record, "metrics", "best"), saved_metrics)
    model = _new_model(config, arm)
    _load_model_state(model, run_dir / "best.safetensors")
    replay = predict_direct_cache(model, validation, 64)
    replay_error = float(np.max(np.abs(replay - saved)))
    _check(replay_error <= 1e-12 and np.array_equal(replay.argmax(axis=1), saved.argmax(axis=1)), f"seed={seed} {arm}: selected checkpoint replay differs")
    final_saved = _read_saved_predictions(run_dir / "final_predictions.csv", validation)
    final_metrics = boundary_metrics(validation, final_saved)
    _compare_records(_read_json(run_dir / "final_metrics.json"), final_metrics)
    return {
        "arm": arm,
        "seed": seed,
        "run_dir": run_dir,
        "record": record,
        "provenance": provenance,
        "probabilities": saved,
        "metrics": saved_metrics,
        "probability_quality": _clean_probability_quality(validation, saved),
        "final_probabilities": final_saved,
        "final_metrics": final_metrics,
        "selected_replay_max_absolute_error": replay_error,
        "predictions_sha256": _sha256(run_dir / "predictions.csv"),
        "final_predictions_sha256": _sha256(run_dir / "final_predictions.csv"),
    }


def _primary_bootstrap(runs: dict[tuple[str, int], dict[str, Any]], validation: BoundaryCache) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    severity_2 = _cohort_mask(validation, "severity_2") & validation["supervision_mask"]
    _check(int(severity_2.sum()) == 62, "Primary severity-2 support differs from 62")
    match_ids = validation["match_ids"][severity_2].astype(str)
    matches = np.asarray(sorted(set(match_ids.tolist())), dtype=str)
    _check(len(matches) == 35, "Primary match support differs from 35")
    candidates = validation["joint_candidate_mask"][severity_2]
    match_rows = {match: np.flatnonzero(match_ids == match) for match in matches.tolist()}
    counts = np.asarray([len(match_rows[match]) for match in matches], dtype=np.int64)
    per_seed = []
    sums = {}
    for seed in SEEDS:
        seed_result = {}
        for arm in ARMS:
            probabilities = runs[(arm, seed)]["probabilities"][severity_2]
            mass = np.clip(np.sum(probabilities * candidates, axis=1, dtype=np.float64), 1e-12, 1.0)
            nll = -np.log(mass)
            values = np.asarray([float(nll[match_rows[match]].sum(dtype=np.float64)) for match in matches], dtype=np.float64)
            sums[(arm, seed)] = values
            seed_result[arm] = float(nll.mean(dtype=np.float64))
        seed_result["delta"] = seed_result["direct"] - seed_result["control"]
        per_seed.append({"seed": seed, **seed_result})
    rng = np.random.default_rng(20261217)
    draws = rng.integers(0, 35, size=(10000, 35))
    replicate_rows = []
    deltas = np.empty(10000, dtype=np.float64)
    for replicate, draw in enumerate(draws):
        multiplicity = np.bincount(draw, minlength=35).astype(np.float64)
        support = float(multiplicity @ counts)
        _check(support > 0, "Bootstrap replicate has no actions")
        row: dict[str, Any] = {"replicate": replicate, "sampled_match_ids": json.dumps(matches[draw].tolist(), ensure_ascii=False, separators=(",", ":"))}
        seed_deltas = []
        for seed in SEEDS:
            direct = float(multiplicity @ sums[("direct", seed)]) / support
            control = float(multiplicity @ sums[("control", seed)]) / support
            delta = direct - control
            row[f"seed_{seed}_direct_nll"] = direct
            row[f"seed_{seed}_control_nll"] = control
            row[f"seed_{seed}_delta"] = delta
            seed_deltas.append(delta)
        row["mean_delta"] = float(np.mean(seed_deltas, dtype=np.float64))
        deltas[replicate] = row["mean_delta"]
        replicate_rows.append(row)
    _check(np.isfinite(deltas).all(), "Primary bootstrap contains non-finite deltas")
    lower, upper = np.quantile(deltas, [0.025, 0.975], method="linear")
    observed = float(np.mean([row["delta"] for row in per_seed], dtype=np.float64))
    summary = {
        "status": "computed",
        "support": 62,
        "matches": 35,
        "ordered_matches": matches.tolist(),
        "seed": 20261217,
        "replicates": 10000,
        "valid_replicates": 10000,
        "draws_per_replicate": 35,
        "quantile_method": "linear",
        "quantiles": [0.025, 0.975],
        "per_seed": per_seed,
        "mean_delta": observed,
        "lower_95": float(lower),
        "upper_95": float(upper),
    }
    return summary, replicate_rows


def _safety_and_decision(runs: dict[tuple[str, int], dict[str, Any]], primary: dict[str, Any]) -> dict[str, Any]:
    gates = []
    for seed in SEEDS:
        direct = runs[("direct", seed)]["metrics"]
        control = runs[("control", seed)]["metrics"]
        for name, path in (
            ("clean_binary_no_offence_recall", ("clean", "binary_offence", "per_class_recall", "No Offence")),
            ("clean_joint_no_offence_recall", ("clean", "joint", "per_class_recall", "No Offence")),
            ("clean_joint_red_recall", ("clean", "joint", "per_class_recall", "Offence - Red")),
        ):
            direct_value = _nested(direct, *path)
            control_value = _nested(control, *path)
            _check(direct_value is not None and control_value is not None, f"Undefined safety metric: {name}")
            gates.append({"gate": name, "scope": f"seed_{seed}", "direct": direct_value, "control": control_value, "delta": direct_value - control_value, "required": ">=0", "passed": direct_value - control_value >= 0.0})
        direct_out = _nested(direct, "primary_severity_2", "out_of_set_error")
        control_out = _nested(control, "primary_severity_2", "out_of_set_error")
        gates.append({"gate": "severity_2_out_of_set_error", "scope": f"seed_{seed}", "direct": direct_out, "control": control_out, "delta": direct_out - control_out, "required": "<=0", "passed": direct_out - control_out <= 0.0})
    for name, path in (
        ("clean_binary_balanced_accuracy", ("clean", "binary_offence", "balanced_accuracy")),
        ("clean_binary_offence_recall", ("clean", "binary_offence", "per_class_recall", "Offence")),
        ("clean_joint_balanced_accuracy", ("clean", "joint", "balanced_accuracy")),
        ("clean_joint_macro_f1", ("clean", "joint", "macro_f1")),
    ):
        direct_values = [_nested(runs[("direct", seed)]["metrics"], *path) for seed in SEEDS]
        control_values = [_nested(runs[("control", seed)]["metrics"], *path) for seed in SEEDS]
        _check(all(value is not None for value in direct_values + control_values), f"Undefined mean safety metric: {name}")
        direct_mean = float(np.mean(direct_values, dtype=np.float64))
        control_mean = float(np.mean(control_values, dtype=np.float64))
        gates.append({"gate": name, "scope": "three_seed_mean", "direct": direct_mean, "control": control_mean, "delta": direct_mean - control_mean, "required": ">=0", "passed": direct_mean - control_mean >= 0.0})
    safety_passed = all(gate["passed"] for gate in gates)
    if not safety_passed:
        decision = "REJECT"
    elif primary["mean_delta"] < 0.0 and primary["upper_95"] < 0.0:
        decision = "ACCEPT"
    elif primary["mean_delta"] > 0.0 and primary["lower_95"] > 0.0:
        decision = "REJECT"
    else:
        decision = "INCONCLUSIVE"
    zero_no_offence = [
        seed for seed in SEEDS
        if _nested(runs[("direct", seed)]["metrics"], "clean", "binary_offence", "per_class_recall", "No Offence") == 0.0
        or _nested(runs[("direct", seed)]["metrics"], "clean", "joint", "per_class_recall", "No Offence") == 0.0
    ]
    return {
        "gates": gates,
        "all_passed": safety_passed,
        "decision": decision,
        "zero_no_offence_absolute_inadequacy_seeds": zero_no_offence,
        "absolute_inadequacy_note": "Zero NoOffence recall is explicitly inadequate in absolute terms even when a nonregression delta passes.",
        "secondary_override": False,
        "automatic_test_unlock": False,
        "automatic_promotion": False,
        "deployment_claim": False,
    }


def _flatten_metrics(prefix: str, value: Any, rows: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        if "confusion_matrix" in value and "per_class_recall" in value:
            for key, item in value.items():
                if key != "confusion_matrix":
                    _flatten_metrics(f"{prefix}.{key}" if prefix else key, item, rows)
            return
        for key, item in value.items():
            _flatten_metrics(f"{prefix}.{key}" if prefix else key, item, rows)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _flatten_metrics(f"{prefix}[{index}]", item, rows)
    elif value is None or isinstance(value, (str, bool, int, float)):
        rows.append({"metric": prefix, "value": value})
    else:
        raise DirectJointError(f"Unsupported metric type at {prefix}")


def _confusion_rows(run: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for kind in ("joint", "binary_offence", "conditional_sanction", "historical_three_class"):
        metric = run["metrics"]["clean"][kind]
        for actual, actual_label in enumerate(metric["labels"]):
            for predicted, predicted_label in enumerate(metric["labels"]):
                rows.append({"arm": run["arm"], "seed": run["seed"], "kind": kind, "actual": actual_label, "predicted": predicted_label, "count": metric["confusion_matrix"][actual][predicted]})
    return rows


def _normalized_report_for_repeat(report: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(report)
    for key in ("created_at", "completed_at", "output_dir", "repeat_of"):
        normalized.pop(key, None)
    return normalized


def report_direct_joint(
    config_path: str | Path,
    study_dir: str | Path,
    output_dir: str | Path | None = None,
    repeat_of: str | Path | None = None,
) -> Path:
    config = load_direct_joint_config(config_path)
    study = Path(study_dir).expanduser().resolve()
    _verify_artifact_manifest(study)
    manifest = _read_json(study / "study_manifest.json")
    _check(manifest.get("status") == "completed" and manifest.get("training_complete") is True and manifest.get("pairing_complete") is True, "Report requires six complete paired runs")
    _check(manifest.get("test_evaluated") is False and manifest.get("smoke") is False and manifest.get("pipeline_validation_only") is False, "Study scope lock failed")
    _check(manifest.get("cross_arm_outcomes_computed") is False and manifest.get("bootstrap_performed") is False, "Study manifest has unexpected prior outcomes")
    _check(_nested(manifest, "config", "file_sha256") == config["config_file_sha256"] and _nested(manifest, "config", "canonical_sha256") == config["canonical_config_sha256"], "Study config differs")
    approval_record = manifest.get("approval", {})
    approval = _verify_approval(config, manifest["audit_dir"], manifest["smoke_dir"], approval_record["path"])
    _check(approval["approval_sha256"] == approval_record["sha256"], "Study approval hash differs")
    _, validation, _ = _audit_caches(config)
    entries = manifest.get("runs")
    _check(isinstance(entries, list) and len(entries) == 6 and {(entry.get("arm"), entry.get("seed")) for entry in entries} == {(arm, seed) for seed in SEEDS for arm in ARMS}, "Study run registry is incomplete")
    loaded = [_load_complete_run(config, study, entry, validation, approval) for entry in entries]
    runs = {(run["arm"], run["seed"]): run for run in loaded}
    for seed in SEEDS:
        control = runs[("control", seed)]["provenance"]
        direct = runs[("direct", seed)]["provenance"]
        for key in ("shared_projection_sha256", "global_torch_rng_sha256", "batch_order_fingerprint", "dropout_mask_fingerprint", "planned_updates", "observed_updates"):
            _check(control[key] == direct[key], f"seed={seed}: report pairing mismatch for {key}")
    primary, bootstrap_rows = _primary_bootstrap(runs, validation)
    safety = _safety_and_decision(runs, primary)
    output = Path(config["reporting"]["output_root"]) / f"boundaryvar-direct-joint-report-{new_run_id()}" if output_dir is None else Path(output_dir).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    public_runs = []
    metric_rows = []
    confusion_rows = []
    calibration_rows = []
    final_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            run = runs[(arm, seed)]
            public = {
                "arm": arm,
                "seed": seed,
                "run_id": run["record"]["run_id"],
                "run_dir": str(run["run_dir"]),
                "best_epoch": run["record"]["best_epoch"],
                "metrics": run["metrics"],
                "clean_probability_quality": run["probability_quality"],
                "selected_replay_max_absolute_error": run["selected_replay_max_absolute_error"],
                "predictions_sha256": run["predictions_sha256"],
                "final_predictions_sha256": run["final_predictions_sha256"],
                "training_provenance": run["provenance"],
            }
            public_runs.append(public)
            flattened = []
            _flatten_metrics("", run["metrics"], flattened)
            _flatten_metrics("clean_probability_quality", run["probability_quality"], flattened)
            for row in flattened:
                metric_rows.append({"arm": arm, "seed": seed, "checkpoint": "selected", **row})
            confusion_rows.extend(_confusion_rows(run))
            for bin_row in run["probability_quality"]["bins"]:
                calibration_rows.append({"arm": arm, "seed": seed, **bin_row})
            final_metrics = run["final_metrics"]
            final_rows.append({"arm": arm, "seed": seed, "epoch": 30, "severity_2_candidate_nll": _nested(final_metrics, "primary_severity_2", "joint_candidate_nll"), "severity_2_out_of_set_error": _nested(final_metrics, "primary_severity_2", "out_of_set_error"), "clean_joint_balanced_accuracy": _nested(final_metrics, "clean", "joint", "balanced_accuracy"), "clean_binary_balanced_accuracy": _nested(final_metrics, "clean", "binary_offence", "balanced_accuracy")})
    for seed in SEEDS:
        direct = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "direct")
        control = next(row for row in final_rows if row["seed"] == seed and row["arm"] == "control")
        for row in (direct, control):
            row["direct_minus_control_severity_2_nll"] = direct["severity_2_candidate_nll"] - control["severity_2_candidate_nll"]
    report = {
        "format_version": 1,
        "experiment": config["experiment"],
        "status": "completed",
        "created_at": _timestamp(),
        "completed_at": None,
        "output_dir": str(output),
        "repeat_of": str(Path(repeat_of).expanduser().resolve()) if repeat_of is not None else None,
        "outcomes_computed": True,
        "scope": {"validation_only": True, "cpu_only": True, "test_evaluated": False, "calibration_used": False, "thresholds_fitted": False},
        "provenance": {
            "study_dir": str(study),
            "study_manifest_sha256": _sha256(study / "study_manifest.json"),
            "study_artifact_manifest_sha256": _sha256(study / "artifact_manifest.json"),
            "config_file_sha256": config["config_file_sha256"],
            "canonical_config_sha256": config["canonical_config_sha256"],
            "implementation_source_sha256": _implementation_source(config)["source_sha256"],
            "input_hashes_sha256": approval["audit"]["input_hashes_sha256"],
            "initialization_hashes_sha256": approval["audit"]["initialization_hashes_sha256"],
            "approval": {"path": str(approval["approval_path"]), "sha256": approval["approval_sha256"], "bindings": approval["bindings"]},
            "scientific_probability_source": "Hash-pinned saved float64 selected-checkpoint predictions.csv; checkpoint replay used only for reproduction audit",
        },
        "runs": public_runs,
        "primary": primary,
        "safety": safety,
        "decision": safety["decision"],
        "final_epoch_sensitivity": {"rows": final_rows, "role": "sensitivity and provenance only; no decision effect"},
        "claim_limits": config["reporting"]["claim_limits"],
        "deterministic_repeat": config["reporting"]["deterministic_repeat"],
    }
    report["completed_at"] = _timestamp()
    _write_csv(output / "metrics.csv", ["arm", "seed", "checkpoint", "metric", "value"], metric_rows)
    _write_csv(output / "confusion_matrices.csv", ["arm", "seed", "kind", "actual", "predicted", "count"], confusion_rows)
    _write_csv(output / "calibration_bins.csv", ["arm", "seed", "bin", "lower", "upper", "support", "mean_confidence", "accuracy", "absolute_gap"], calibration_rows)
    _write_csv(output / "primary_bootstrap.csv", list(bootstrap_rows[0]), bootstrap_rows)
    _write_csv(output / "final_epoch_sensitivity.csv", list(final_rows[0]), final_rows)
    paired_rows = [{"seed": row["seed"], "control_severity_2_nll": row["control"], "direct_severity_2_nll": row["direct"], "direct_minus_control": row["delta"]} for row in primary["per_seed"]]
    _write_csv(output / "paired.csv", list(paired_rows[0]), paired_rows)
    with (output / "report.md").open("w", encoding="utf-8") as handle:
        handle.write("# BoundaryVAR direct-joint review\n\n")
        handle.write("Validation-only evidence from six fresh frozen-feature models. No test, calibration, promotion, or deployment is unlocked.\n\n")
        handle.write("| seed | control severity-2 NLL | direct severity-2 NLL | direct-control |\n| --- | --- | --- | --- |\n")
        for row in paired_rows:
            handle.write(f"| {row['seed']} | {row['control_severity_2_nll']!r} | {row['direct_severity_2_nll']!r} | {row['direct_minus_control']!r} |\n")
        handle.write(f"\nMean delta: `{primary['mean_delta']!r}`; paired match-cluster 95% percentile interval: `[{primary['lower_95']!r}, {primary['upper_95']!r}]` from 10,000 finite replicates.\n\n")
        handle.write(f"Decision: **{safety['decision']}**. Safety gates passed: **{safety['all_passed']}**. Zero NoOffence absolute inadequacy seeds: `{safety['zero_no_offence_absolute_inadequacy_seeds']}`.\n\n")
        handle.write("Complete per-arm classification, conditional sanction, NLL/Brier/ECE/MCE, confusion, grey-area, overall-supervised, Between descriptive, final-epoch sensitivity, bootstrap, and provenance artifacts accompany this report. ACCEPT permits final-protocol review only.\n")
    _write_json(output / "replay_source.json", _implementation_source(config))
    _write_json(output / "environment.json", _environment_record())
    _write_json(output / "direct_joint_report.json", report)
    if repeat_of is not None:
        previous = Path(repeat_of).expanduser().resolve()
        _verify_artifact_manifest(previous)
        for name in ("metrics.csv", "confusion_matrices.csv", "calibration_bins.csv", "primary_bootstrap.csv", "final_epoch_sensitivity.csv", "paired.csv", "report.md"):
            _check((output / name).read_bytes() == (previous / name).read_bytes(), f"Deterministic report repeat differs: {name}")
        previous_report = _read_json(previous / "direct_joint_report.json")
        _check(_normalized_report_for_repeat(report) == _normalized_report_for_repeat(previous_report), "Deterministic report JSON repeat differs")
    _write_artifact_manifest(output)
    return output

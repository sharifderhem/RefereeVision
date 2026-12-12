from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import yaml

from .runtime import environment_info


BOUNDARYVAR_ADAPT_CONFIG_SHA256 = "d08a7bc8ed5c91473eccc566e34a1620aacd3d4d901980f23a3d7d07b729bc58"
ARMS = ("frozen", "adapted")
SEEDS = (42, 43, 44)


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def canonical_sha256(value) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: str | Path, value) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, default=str)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def load_adaptation_config(path: str | Path) -> dict:
    config_path = Path(path).expanduser().resolve()
    raw = config_path.read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest()
    if actual_hash != BOUNDARYVAR_ADAPT_CONFIG_SHA256:
        raise ValueError(
            "BoundaryVAR-Adapt requires the immutable complete experiment configuration; "
            f"expected SHA256 {BOUNDARYVAR_ADAPT_CONFIG_SHA256}, got {actual_hash}"
        )
    config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError("BoundaryVAR-Adapt configuration must be a mapping")
    config = deepcopy(config)
    if config["experiment"]["id"] != "boundaryvar-adapt" or config["experiment"]["status"] != "pre_registered":
        raise ValueError("Unexpected BoundaryVAR-Adapt experiment identity")
    if tuple(config["study"]["arms"]) != ARMS or tuple(config["study"]["seeds"]) != SEEDS:
        raise ValueError("BoundaryVAR-Adapt requires frozen/adapted arms and seeds 42, 43, 44")
    if config["study"]["expected_new_runs"] != 6:
        raise ValueError("BoundaryVAR-Adapt requires exactly six fresh scientific runs")
    for section, key in (
        ("data", "root"),
        ("data", "train_manifest"),
        ("data", "validation_manifest"),
        ("data", "train_cache"),
        ("data", "validation_cache"),
        ("training", "output_dir"),
        ("reporting", "output_prefix"),
    ):
        value = config[section][key]
        config[section][key] = str((config_path.parent / value).resolve())
    config["config_path"] = str(config_path)
    validate_frozen_protocol(config)
    return config


def validate_frozen_protocol(config: dict) -> None:
    training = config["training"]
    model = config["model"]
    compute = config["compute"]
    expected = {
        "epochs": 8,
        "effective_action_batch_size": 16,
        "action_microbatch_size": 1,
        "view_chunk_size": 1,
        "gradient_accumulation_steps": 16,
        "fit_actions_in_order": 2288,
        "supervised_fit_actions": 2214,
        "expected_optimizer_steps_per_epoch": 143,
        "expected_optimizer_steps_total": 1144,
        "final_effective_batch_actions": 16,
    }
    for key, value in expected.items():
        if training[key] != value:
            raise ValueError(f"Immutable training.{key} must be {value}")
    if training["optimizer"] != "AdamW" or training["scheduler"] != "constant":
        raise ValueError("BoundaryVAR-Adapt requires AdamW with a constant scheduler")
    if training["warmup_steps"] != 0 or training["gradient_clipping"] != "none":
        raise ValueError("BoundaryVAR-Adapt forbids warmup and gradient clipping")
    if training["betas"] != [0.9, 0.999] or float(training["epsilon"]) != 1e-8:
        raise ValueError("Unexpected AdamW settings")
    if training["class_weighting"] != "none" or training["resampling"] != "none":
        raise ValueError("BoundaryVAR-Adapt forbids class weighting and resampling")
    if training["thresholds"] != "none" or training["fitted_calibration"] != "none":
        raise ValueError("BoundaryVAR-Adapt forbids thresholds and fitted calibration")
    if model["head"]["architecture"] != "BoundaryVARModel" or model["head"]["pooling"] != "max":
        raise ValueError("BoundaryVAR-Adapt requires the existing max-pooled BoundaryVARModel head")
    if model["backbone"]["preserved_three_class_checkpoint"] != "forbidden":
        raise ValueError("A preserved three-class checkpoint is forbidden")
    if model["augmentation"] != {"enabled": False, "horizontal_flip": False, "color_jitter": False}:
        raise ValueError("BoundaryVAR-Adapt requires deterministic preprocessing without augmentation")
    if compute["scientific"]["hard_total_t4_hours"] != 48.0:
        raise ValueError("The scientific cumulative hard cap must be 48 T4 hours")
    if compute["launch_gate"]["maximum_projected_total_t4_hours"] != 48.0:
        raise ValueError("The launch projection cap must be 48 T4 hours")
    if config["checkpoint_selection"]["metric"] != "raw_validation_severity_2_joint_candidate_nll":
        raise ValueError("Checkpoint selection must use raw validation severity-2 candidate NLL")
    if config["checkpoint_selection"]["tie_rule"] != "earliest_epoch":
        raise ValueError("Checkpoint selection ties must use the earliest epoch")
    for key in ("test", "test_path", "test_manifest", "test_cache", "test_split"):
        if key in config.get("data", {}):
            raise ValueError(f"Test configuration is forbidden: data.{key}")


def frozen_config_record(config: dict) -> dict:
    return {
        "format_version": 1,
        "source_config": config["config_path"],
        "source_config_sha256": sha256_file(config["config_path"]),
        "canonical_config_sha256": canonical_sha256(config),
        "config": config,
    }


def source_files(config: dict) -> dict[str, str]:
    repository = Path(config["config_path"]).resolve().parents[2]
    names = (
        "src/football_referee/adaptation_config.py",
        "src/football_referee/adaptation_data.py",
        "src/football_referee/adaptation_model.py",
        "src/football_referee/adaptation_training.py",
        "src/football_referee/adaptation_compute.py",
        "src/football_referee/adaptation_study.py",
        "src/football_referee/adaptation_reporting.py",
        "src/football_referee/boundary_model.py",
        "src/football_referee/boundary_training.py",
        "src/football_referee/objectives.py",
        "src/football_referee/pooling_reporting.py",
        "src/football_referee/features.py",
        "src/football_referee/transforms.py",
        "src/football_referee/video.py",
        "src/football_referee/runtime.py",
        "experiments/run_boundary_adapt.py",
        "experiments/compare_boundary_adapt.py",
    )
    result = {}
    for name in names:
        path = repository / name
        if not path.is_file():
            raise FileNotFoundError(f"Required BoundaryVAR-Adapt source file is missing: {path}")
        result[name] = sha256_file(path)
    return result


def source_record(config: dict) -> dict:
    revision = None
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(config["config_path"]).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        revision = completed.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        pass
    files = source_files(config)
    return {
        "code_revision": revision,
        "source_files_sha256": files,
        "source_fingerprint_sha256": canonical_sha256(
            {"code_revision": revision, "source_files_sha256": files}
        ),
    }


def environment_signature() -> dict:
    environment = environment_info()
    return {
        "python": environment["python"],
        "packages": environment["packages"],
        "cuda_version": environment["cuda_version"],
        "gpu_name": environment["gpu_name"],
    }


def save_frozen_config(config: dict, path: str | Path) -> dict:
    record = frozen_config_record(config)
    write_json_atomic(path, record)
    return record


def refuse_test_arguments(parser, argv: list[str]) -> None:
    for index, argument in enumerate(argv):
        normalized = argument.lower()
        if normalized in {"test", "--test", "--evaluate-test"} or normalized.startswith("--test-"):
            parser.error("BoundaryVAR-Adapt is validation-only; test arguments are refused")
        if normalized.startswith("--split=") and normalized.split("=", 1)[1] == "test":
            parser.error("BoundaryVAR-Adapt is validation-only; test split arguments are refused")
        if normalized == "--split" and index + 1 < len(argv) and argv[index + 1].lower() == "test":
            parser.error("BoundaryVAR-Adapt is validation-only; test split arguments are refused")

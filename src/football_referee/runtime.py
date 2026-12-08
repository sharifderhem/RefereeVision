from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch


PACKAGES = ["torch", "torchvision", "transformers", "accelerate", "numpy", "opencv-python-headless", "scikit-learn"]


def new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def experiment_id(config: dict) -> str:
    return str(config.get("experiment", {}).get("id", "default"))


def source_provenance(config: dict) -> dict:
    config_path = config.get("config_path")
    config_hash = None
    code_revision = None
    if config_path:
        path = Path(config_path)
        config_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=path.parent,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            code_revision = result.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "source_config": config_path,
        "config_sha256": config_hash,
        "code_revision": code_revision,
    }


def set_reproducibility(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def environment_info() -> dict:
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def write_json(path: str | Path, value: dict) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


PATH_SETTINGS = (
    ("data", "root"),
    ("model", "checkpoint"),
    ("training", "output_dir"),
    ("evaluation", "output_dir"),
)


def load_config(path: str | Path) -> dict:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")

    config = deepcopy(config)
    for section, key in PATH_SETTINGS:
        value = config.get(section, {}).get(key)
        if value:
            config[section][key] = str((config_path.parent / value).resolve())

    config["config_path"] = str(config_path)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    labels = config["model"]["labels"]
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("model.labels must contain at least two unique labels")
    if config["model"]["pooling"] not in {"max", "mean"}:
        raise ValueError("model.pooling must be 'max' or 'mean'")
    if config["video"]["num_frames"] < 2 or config["video"]["num_frames"] % 2:
        raise ValueError("video.num_frames must be a positive even number")
    if config["video"]["frame_size"] < 1:
        raise ValueError("video.frame_size must be positive")
    if config["model"]["view_chunk_size"] < 0:
        raise ValueError("model.view_chunk_size cannot be negative")

    weights = config["training"]["class_weights"]
    if weights != "balanced":
        if not isinstance(weights, list) or len(weights) != len(labels):
            raise ValueError("training.class_weights must be 'balanced' or match model.labels")
        if any(weight <= 0 for weight in weights):
            raise ValueError("training.class_weights values must be positive")


def save_config(config: dict, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

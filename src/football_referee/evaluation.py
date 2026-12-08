from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import save_config
from .dataset import SoccerNetFoulDataset, multi_view_collate
from .metrics import classification_metrics, save_evaluation_artifacts
from .model import build_model
from .runtime import environment_info, experiment_id, new_run_id, source_provenance, write_json
from .transforms import VideoTransform


def run_evaluation(
    config: dict,
    checkpoint: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    batch_size: int | None = None,
    output_dir: str | None = None,
) -> tuple[Path, dict]:
    split = split or config["data"]["splits"]["validation"]
    checkpoint = checkpoint or config["model"].get("checkpoint")
    if not checkpoint:
        raise ValueError("An evaluation checkpoint is required")

    evaluation_config = config["evaluation"]
    output_root = Path(output_dir or evaluation_config["output_dir"]).expanduser().resolve()
    evaluation_config["output_dir"] = str(output_root)
    experiment_name = experiment_id(config)
    run_dir = output_root / experiment_name / split / new_run_id()
    run_dir.mkdir(parents=True, exist_ok=False)

    dataset = SoccerNetFoulDataset(
        data_root=config["data"]["root"],
        split=split,
        num_frames=config["video"]["num_frames"],
        transform=VideoTransform(config, is_train=False),
        limit=limit,
    )
    if not dataset:
        raise ValueError(f"No labelled actions are available in split '{split}'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, checkpoint=checkpoint).to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size or evaluation_config["batch_size"],
        shuffle=False,
        num_workers=evaluation_config["num_workers"],
        collate_fn=multi_view_collate,
        pin_memory=device.type == "cuda",
    )

    logits = []
    labels = []
    with torch.inference_mode():
        for batch in loader:
            labels.append(batch.pop("labels").numpy())
            batch = {key: value.to(device) for key, value in batch.items()}
            logits.append(model(**batch).logits.cpu().numpy())

    logits_array = np.concatenate(logits)
    labels_array = np.concatenate(labels)
    metrics, report, matrix, predictions = classification_metrics(
        logits_array,
        labels_array,
        len(config["model"]["labels"]),
    )
    metrics.update({"samples": len(dataset), "split": split, "device": str(device)})

    save_config(config, run_dir / "resolved_config.yaml")
    write_json(run_dir / "environment.json", environment_info())
    write_json(run_dir / "dataset.json", dataset.stats)
    write_json(
        run_dir / "source.json",
        {
            "run_id": run_dir.name,
            "experiment": experiment_name,
            "baseline": config.get("experiment", {}).get("baseline"),
            "seed": config["training"]["seed"],
            **source_provenance(config),
            "checkpoint": str(Path(checkpoint).expanduser().resolve()),
            "limit": limit,
        },
    )
    save_evaluation_artifacts(
        run_dir,
        metrics,
        report,
        matrix,
        logits_array,
        labels_array,
        predictions,
        dataset.samples,
        config["model"]["labels"],
    )
    return run_dir, metrics

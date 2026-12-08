from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .video import decode_video


SEVERITY_LABELS = {1.0: 1, 3.0: 2, 5.0: 2}


def severity_label(action: dict) -> tuple[int | None, str | None]:
    offence = str(action.get("Offence") or "").strip().lower()
    if not offence:
        return None, "unlabelled_actions"
    if offence == "between":
        return None, "ambiguous_actions"
    if offence == "no offence":
        return 0, None
    if offence != "offence":
        return None, "unsupported_offence"

    severity = action.get("Severity")
    if severity in (None, ""):
        return None, "missing_severity"
    try:
        label = SEVERITY_LABELS.get(float(severity))
    except (TypeError, ValueError):
        label = None
    return label, None if label is not None else "unsupported_severity"


def natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)]


def load_split_samples(data_root: str | Path, split: str) -> tuple[list[dict], dict]:
    split_dir = Path(data_root) / split
    annotation_path = split_dir / "annotations.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotations: {annotation_path}")

    with annotation_path.open(encoding="utf-8") as handle:
        annotations = json.load(handle)

    stats = Counter()
    samples = []
    actions = annotations.get("Actions", {})
    stats["actions_total"] = len(actions)

    for action_id, action in actions.items():
        label, skip_reason = severity_label(action)
        if skip_reason:
            stats[skip_reason] += 1
            continue

        action_dir = split_dir / f"action_{action_id}"
        if not action_dir.is_dir():
            stats["missing_action_folders"] += 1
            continue

        clip_paths = sorted(action_dir.glob("*.mp4"), key=natural_key)
        if not clip_paths:
            stats["actions_without_clips"] += 1
            continue

        samples.append(
            {
                "action_id": str(action_id),
                "label": label,
                "clip_paths": clip_paths,
                "view_count": len(clip_paths),
            }
        )
        stats["clips_total"] += len(clip_paths)

    stats["usable_actions"] = len(samples)
    stats["class_counts"] = dict(sorted(Counter(sample["label"] for sample in samples).items()))
    return samples, dict(stats)


class SoccerNetFoulDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split: str,
        num_frames: int,
        transform=None,
        limit: int | None = None,
    ) -> None:
        self.samples, self.stats = load_split_samples(data_root, split)
        if limit is not None:
            self.samples = self.samples[:limit]
        self.stats["selected_actions"] = len(self.samples)
        self.num_frames = num_frames
        self.transform = transform
        self.split = split

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int]:
        if self.transform is None:
            raise ValueError("A video transform is required")

        sample = self.samples[index]
        views = [self.transform(self._load_frames(path)) for path in sample["clip_paths"]]
        return {
            "pixel_values": torch.stack(views),
            "labels": sample["label"],
        }

    def _load_frames(self, clip_path: Path):
        return decode_video(clip_path, self.num_frames)


def multi_view_collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    max_views = max(item["pixel_values"].shape[0] for item in batch)
    videos = []
    view_counts = []
    labels = []

    for item in batch:
        views = item["pixel_values"]
        view_count = views.shape[0]
        view_counts.append(view_count)
        labels.append(item["labels"])
        if view_count < max_views:
            padding = torch.zeros(max_views - view_count, *views.shape[1:], dtype=views.dtype)
            views = torch.cat([views, padding])
        videos.append(views)

    return {
        "pixel_values": torch.stack(videos),
        "clip_counts": torch.tensor(view_counts, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }

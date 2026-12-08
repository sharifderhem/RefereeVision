from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import VideoMAEConfig, VideoMAEModel
from transformers.modeling_outputs import SequenceClassifierOutput


class MultiViewVideoMAE(nn.Module):
    def __init__(self, backbone: VideoMAEModel, labels: list[str], dropout: float, pooling: str, view_chunk_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.labels = labels
        self.num_labels = len(labels)
        self.pooling = pooling
        self.view_chunk_size = view_chunk_size
        self.classifier = nn.Sequential(
            nn.LayerNorm(backbone.config.hidden_size),
            nn.Dropout(dropout),
            nn.Linear(backbone.config.hidden_size, self.num_labels),
        )
        self.config = backbone.config
        self.config.num_labels = self.num_labels
        self.config.id2label = {index: label for index, label in enumerate(labels)}
        self.config.label2id = {label: index for index, label in enumerate(labels)}
        self.config.architectures = [self.__class__.__name__]

    def forward(
        self,
        pixel_values: torch.Tensor,
        clip_counts: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> SequenceClassifierOutput:
        batch_size, max_views, frames, channels, height, width = pixel_values.shape
        flat_videos = pixel_values.reshape(batch_size * max_views, frames, channels, height, width)
        chunk_size = self.view_chunk_size or flat_videos.shape[0]
        features = []
        for chunk in flat_videos.split(chunk_size):
            output = self.backbone(chunk)
            features.append(output.last_hidden_state.mean(dim=1))
        features = torch.cat(features).reshape(batch_size, max_views, -1)

        view_indices = torch.arange(max_views, device=features.device).unsqueeze(0)
        valid_views = view_indices < clip_counts.to(features.device).unsqueeze(1)
        if self.pooling == "max":
            features = features.masked_fill(~valid_views.unsqueeze(-1), float("-inf"))
            pooled = features.max(dim=1).values
        else:
            masked_features = features * valid_views.unsqueeze(-1)
            pooled = masked_features.sum(dim=1) / clip_counts.to(features.device).clamp(min=1).unsqueeze(1)

        logits = self.classifier(pooled)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)

    def freeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True


def build_model(config: dict, checkpoint: str | Path | None = None) -> MultiViewVideoMAE:
    model_config = config["model"]
    source = str(checkpoint or model_config["name"])
    if checkpoint:
        backbone = VideoMAEModel(VideoMAEConfig.from_pretrained(source))
    else:
        backbone = VideoMAEModel.from_pretrained(source)
    model = MultiViewVideoMAE(
        backbone=backbone,
        labels=model_config["labels"],
        dropout=model_config.get("dropout", 0.5),
        pooling=model_config.get("pooling", "max"),
        view_chunk_size=model_config.get("view_chunk_size", 0),
    )
    if checkpoint:
        state_dict = _load_state_dict(Path(checkpoint))
        state_dict = _migrate_attention_biases(state_dict, set(model.state_dict()))
        model.load_state_dict(state_dict)
    return model


def _migrate_attention_biases(state_dict: dict, target_keys: set[str]) -> dict:
    suffixes = {
        ".attention.attention.q_bias": ".attention.attention.query.bias",
        ".attention.attention.v_bias": ".attention.attention.value.bias",
    }
    for key in list(state_dict):
        for old_suffix, new_suffix in suffixes.items():
            if key.endswith(old_suffix):
                new_key = key[: -len(old_suffix)] + new_suffix
                if key not in target_keys and new_key in target_keys:
                    state_dict[new_key] = state_dict.pop(key)
    return state_dict


def _load_state_dict(checkpoint: Path) -> dict[str, torch.Tensor]:
    safetensors_path = checkpoint / "model.safetensors"
    if safetensors_path.is_file():
        return load_file(safetensors_path)
    pytorch_path = checkpoint / "pytorch_model.bin"
    if pytorch_path.is_file():
        return torch.load(pytorch_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No model weights found in {checkpoint}")

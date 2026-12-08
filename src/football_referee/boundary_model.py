from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn


@dataclass
class BoundaryModelOutput:
    pooled_embeddings: torch.Tensor
    offence_logits: torch.Tensor
    sanction_logits: torch.Tensor
    per_view_offence_logits: torch.Tensor
    per_view_sanction_logits: torch.Tensor

    @property
    def pooled_offence_logits(self) -> torch.Tensor:
        return self.offence_logits

    @property
    def pooled_sanction_logits(self) -> torch.Tensor:
        return self.sanction_logits


class BoundaryVARModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        pooling: str = "max",
    ) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if pooling not in {"max", "mean"}:
            raise ValueError("pooling must be 'max' or 'mean'")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.pooling = pooling
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.offence_head = nn.Linear(hidden_dim, 2)
        self.sanction_head = nn.Linear(hidden_dim, 3)

    def forward(self, embeddings: torch.Tensor, view_mask: torch.Tensor) -> BoundaryModelOutput:
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.input_dim:
            raise ValueError(f"embeddings must have shape [N, V, {self.input_dim}]")
        if view_mask.shape != embeddings.shape[:-1]:
            raise ValueError("view_mask must match the leading embedding dimensions")
        if not embeddings.dtype.is_floating_point:
            raise TypeError("embeddings must have a floating-point dtype")
        view_mask = view_mask.to(device=embeddings.device, dtype=torch.bool)
        if not view_mask.any(dim=1).all():
            raise ValueError("every action must contain at least one valid view")

        per_view_embeddings = self.projection(embeddings)
        if self.pooling == "max":
            pooled = per_view_embeddings.masked_fill(~view_mask.unsqueeze(-1), -torch.inf).max(dim=1).values
        else:
            masked = per_view_embeddings * view_mask.unsqueeze(-1).to(per_view_embeddings.dtype)
            pooled = masked.sum(dim=1) / view_mask.sum(dim=1, keepdim=True).clamp(min=1)

        per_view_offence = self.offence_head(per_view_embeddings)
        per_view_sanction = self.sanction_head(per_view_embeddings)
        per_view_offence = per_view_offence.masked_fill(~view_mask.unsqueeze(-1), 0.0)
        per_view_sanction = per_view_sanction.masked_fill(~view_mask.unsqueeze(-1), 0.0)
        return BoundaryModelOutput(
            pooled_embeddings=pooled,
            offence_logits=self.offence_head(pooled),
            sanction_logits=self.sanction_head(pooled),
            per_view_offence_logits=per_view_offence,
            per_view_sanction_logits=per_view_sanction,
        )

    def portable_metadata(self) -> dict:
        return {
            "architecture": "BoundaryVARModel",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "pooling": self.pooling,
            "offence_classes": ["No Offence", "Offence"],
            "conditional_sanction_classes": ["No Card", "Yellow", "Red"],
            "joint_classes": [
                "No Offence",
                "Offence - No Card",
                "Offence - Yellow",
                "Offence - Red",
            ],
            "joint_probability_rule": "p(No Offence), p(Offence) * p(sanction | Offence)",
            "absent_view_logits": "zero-filled; use view_mask for subset analysis",
        }


def save_boundary_checkpoint(model: BoundaryVARModel, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, str(output_path))


def load_boundary_checkpoint(model: BoundaryVARModel, path: str | Path) -> BoundaryVARModel:
    state = load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True)
    return model

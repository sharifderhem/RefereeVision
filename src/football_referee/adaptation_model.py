from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import VideoMAEModel

from .adaptation_config import canonical_sha256
from .boundary_model import BoundaryModelOutput, BoundaryVARModel


@dataclass
class AdaptedForward:
    output: BoundaryModelOutput
    embeddings: torch.Tensor
    view_embeddings: list[torch.Tensor]
    dropout_record: dict | None


class IndependentHeadDropout:
    def __init__(self, seed: int, probability: float) -> None:
        if not 0.0 <= probability < 1.0:
            raise ValueError("dropout probability must be in [0, 1)")
        self.seed = int(seed)
        self.probability = float(probability)
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed)
        self.counter = 0
        self.records: list[dict] = []

    def next_mask(self, shape: torch.Size, device: torch.device) -> tuple[torch.Tensor, dict]:
        keep = (torch.rand(tuple(shape), generator=self.generator, dtype=torch.float32) >= self.probability).to(
            dtype=torch.float32
        )
        digest = hashlib.sha256(keep.to(dtype=torch.uint8).numpy().tobytes(order="C")).hexdigest()
        record = {
            "stream_index": self.counter,
            "shape": list(shape),
            "mask_sha256": digest,
            "kept": int(keep.sum()),
            "elements": int(keep.numel()),
        }
        self.counter += 1
        self.records.append(record)
        return keep.to(device=device), record

    def record_context(self, record: dict | None, **context) -> None:
        if record is not None:
            record.update(context)

    @property
    def fingerprint(self) -> str:
        return canonical_sha256(self.records)

    def state_dict(self) -> dict:
        return {
            "seed": self.seed,
            "probability": self.probability,
            "generator_state": self.generator.get_state(),
            "counter": self.counter,
            "records": self.records,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["seed"]) != self.seed or float(state["probability"]) != self.probability:
            raise ValueError("Head-dropout stream identity mismatch")
        self.generator.set_state(state["generator_state"])
        self.counter = int(state["counter"])
        self.records = list(state["records"])
        if self.counter != len(self.records):
            raise ValueError("Head-dropout stream counter/event mismatch")


def forward_head(
    head: BoundaryVARModel,
    embeddings: torch.Tensor,
    view_mask: torch.Tensor,
    dropout_stream: IndependentHeadDropout | None = None,
) -> tuple[BoundaryModelOutput, dict | None]:
    if embeddings.ndim != 3 or embeddings.shape[-1] != head.input_dim:
        raise ValueError(f"embeddings must have shape [N, V, {head.input_dim}]")
    if view_mask.shape != embeddings.shape[:-1]:
        raise ValueError("view_mask must match the leading embedding dimensions")
    if embeddings.dtype != torch.float32:
        raise TypeError("BoundaryVAR heads and embeddings must remain FP32")
    view_mask = view_mask.to(device=embeddings.device, dtype=torch.bool)
    if not view_mask.any(dim=1).all():
        raise ValueError("every action must contain at least one valid view")
    valid_values = embeddings[view_mask]
    if not torch.isfinite(valid_values).all():
        raise ValueError("Valid-view embeddings must be finite")
    embeddings = torch.where(view_mask.unsqueeze(-1), embeddings, torch.zeros_like(embeddings))

    per_view = head.projection[0](embeddings)
    per_view = head.projection[1](per_view)
    dropout_record = None
    if head.training and head.dropout > 0.0:
        if dropout_stream is None:
            raise ValueError("Training requires an independent head-dropout stream")
        keep, dropout_record = dropout_stream.next_mask(per_view.shape, per_view.device)
        per_view = per_view * keep / (1.0 - head.dropout)
    pooled = per_view.masked_fill(~view_mask.unsqueeze(-1), -torch.inf).max(dim=1).values
    per_view_offence = head.offence_head(per_view).masked_fill(~view_mask.unsqueeze(-1), 0.0)
    per_view_sanction = head.sanction_head(per_view).masked_fill(~view_mask.unsqueeze(-1), 0.0)
    output = BoundaryModelOutput(
        pooled_embeddings=pooled,
        offence_logits=head.offence_head(pooled),
        sanction_logits=head.sanction_head(pooled),
        per_view_offence_logits=per_view_offence,
        per_view_sanction_logits=per_view_sanction,
    )
    return output, dropout_record


class BoundaryAdaptationModel(nn.Module):
    def __init__(self, head: BoundaryVARModel, backbone: VideoMAEModel | None, adapted: bool) -> None:
        super().__init__()
        self.head = head
        self.backbone = backbone
        self.adapted = bool(adapted)
        self.float()
        if self.backbone is not None:
            self.backbone.requires_grad_(self.adapted)

    def detach_frozen_backbone(self) -> None:
        if self.adapted:
            raise ValueError("Only the frozen arm can detach its backbone after parity/identity audits")
        self.backbone = None

    def forward_cached(
        self,
        embeddings: torch.Tensor,
        view_mask: torch.Tensor,
        dropout_stream: IndependentHeadDropout,
    ) -> AdaptedForward:
        output, dropout_record = forward_head(self.head, embeddings, view_mask, dropout_stream)
        return AdaptedForward(output, embeddings, [], dropout_record)

    def forward_raw(
        self,
        pixel_values: torch.Tensor,
        view_mask: torch.Tensor,
        dropout_stream: IndependentHeadDropout,
        view_chunk_size: int = 1,
    ) -> AdaptedForward:
        if self.backbone is None:
            raise RuntimeError("Raw forward requires the pinned VideoMAE backbone")
        if view_chunk_size != 1:
            raise ValueError("BoundaryVAR-Adapt requires view_chunk_size=1")
        if pixel_values.ndim != 5 or view_mask.shape != pixel_values.shape[:1]:
            raise ValueError("Raw action input must have pixel shape [V, T, C, H, W] and mask [V]")
        view_mask = view_mask.to(device=pixel_values.device, dtype=torch.bool)
        if not view_mask.any():
            raise ValueError("every action must contain at least one valid view")
        if not torch.isfinite(pixel_values[view_mask]).all():
            raise ValueError("Valid-view pixels must be finite")
        device = next(self.head.parameters()).device
        view_embeddings = []
        for index in range(pixel_values.shape[0]):
            if not bool(view_mask[index]):
                view_embeddings.append(None)
                continue
            chunk = pixel_values[index : index + 1].to(device=device, dtype=torch.float32)
            use_autocast = self.adapted and device.type == "cuda" and self.training
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_autocast):
                encoded = self.backbone(pixel_values=chunk).last_hidden_state.mean(dim=1)
            encoded = encoded.float()
            if encoded.shape != (1, self.head.input_dim):
                raise ValueError("Pinned backbone hidden size does not match the BoundaryVAR head")
            if self.training and self.adapted:
                encoded.retain_grad()
            view_embeddings.append(encoded)
        first = next(value for value in view_embeddings if value is not None)
        embeddings = torch.stack(
            [value if value is not None else torch.zeros_like(first) for value in view_embeddings],
            dim=1,
        )
        output, dropout_record = forward_head(self.head, embeddings, view_mask.unsqueeze(0), dropout_stream)
        return AdaptedForward(
            output,
            embeddings,
            [value for value in view_embeddings if value is not None],
            dropout_record,
        )


def build_head(config: dict) -> BoundaryVARModel:
    settings = config["model"]["head"]
    return BoundaryVARModel(
        input_dim=int(settings["input_dim"]),
        hidden_dim=int(settings["hidden_dim"]),
        dropout=float(settings["dropout"]),
        pooling=settings["pooling"],
    )


def load_pinned_backbone(config: dict) -> VideoMAEModel:
    settings = config["model"]["backbone"]
    backbone = VideoMAEModel.from_pretrained(
        settings["name"],
        revision=settings["revision"],
        hidden_dropout_prob=float(settings["hidden_dropout"]),
        attention_probs_dropout_prob=float(settings["attention_dropout"]),
        drop_path_rate=float(settings["drop_path_rate"]),
    )
    for name, expected in (
        ("hidden_dropout_prob", float(settings["hidden_dropout"])),
        ("attention_probs_dropout_prob", float(settings["attention_dropout"])),
        ("drop_path_rate", float(settings["drop_path_rate"])),
    ):
        if hasattr(backbone.config, name) and float(getattr(backbone.config, name)) != expected:
            raise ValueError(f"Pinned backbone did not disable {name}")
    backbone.float()
    return backbone


def enable_adaptation(backbone: VideoMAEModel) -> None:
    backbone.requires_grad_(True)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not backbone.is_gradient_checkpointing:
        raise RuntimeError("Non-reentrant backbone activation checkpointing was not enabled")


def parameter_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        tensor = parameter.detach().cpu().contiguous()
        array = tensor.numpy()
        if array.dtype.byteorder == ">":
            array = array.byteswap().view(array.dtype.newbyteorder("<"))
        descriptor = canonical_sha256({"name": name, "dtype": str(tensor.dtype), "shape": list(tensor.shape)})
        digest.update(descriptor.encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def save_shared_head(head: BoundaryVARModel, path: str | Path) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.detach().cpu().contiguous() for name, value in head.state_dict().items()}, str(output))
    return parameter_sha256(head)


def load_shared_head(head: BoundaryVARModel, path: str | Path, expected_sha256: str) -> None:
    state = load_file(str(path), device="cpu")
    head.load_state_dict(state, strict=True)
    if parameter_sha256(head) != expected_sha256:
        raise ValueError("Shared initial head state/hash mismatch")


def save_full_checkpoint(model: BoundaryAdaptationModel, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    for name, tensor in model.state_dict().items():
        if model.backbone is None and name.startswith("backbone."):
            continue
        state[name] = tensor.detach().cpu().contiguous()
    if not state:
        raise RuntimeError("Refusing to export an empty frozen-head checkpoint")
    save_file(state, str(output))


def load_full_checkpoint(model: BoundaryAdaptationModel, path: str | Path) -> None:
    state = load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.float()


def assert_finite_parameters(module: nn.Module) -> None:
    for name, parameter in module.named_parameters():
        if not torch.isfinite(parameter.detach()).all():
            raise FloatingPointError(f"Non-finite parameter: {name}")


def audit_head_masking(head: BoundaryVARModel) -> dict:
    was_training = head.training
    head.eval()
    generator = torch.Generator().manual_seed(9182)
    device = next(head.parameters()).device
    embeddings = torch.randn((2, 3, head.input_dim), generator=generator, dtype=torch.float32).to(device)
    mask = torch.tensor([[True, False, True], [True, False, False]], device=device)
    embeddings[0, 1] = float("nan")
    embeddings[1, 1] = float("inf")
    baseline = embeddings.clone()
    baseline[~mask] = 0.0
    stream = IndependentHeadDropout(1, head.dropout)
    with torch.inference_mode():
        masked, _ = forward_head(head, embeddings, mask, stream)
        clean, _ = forward_head(head, baseline, mask, stream)
        singleton, _ = forward_head(head, baseline[1:, :1], mask[1:, :1], stream)
    try:
        forward_head(head, baseline[:1], torch.zeros((1, 3), dtype=torch.bool, device=device), stream)
    except ValueError:
        all_invalid_rejected = True
    else:
        all_invalid_rejected = False
    comparisons = {
        "offence": float((masked.offence_logits - clean.offence_logits).abs().max()),
        "sanction": float((masked.sanction_logits - clean.sanction_logits).abs().max()),
        "singleton_offence": float((clean.offence_logits[1:] - singleton.offence_logits).abs().max()),
        "singleton_sanction": float((clean.sanction_logits[1:] - singleton.sanction_logits).abs().max()),
    }
    if (
        not all_invalid_rejected
        or comparisons["offence"] != 0.0
        or comparisons["sanction"] != 0.0
        or comparisons["singleton_offence"] > 1e-6
        or comparisons["singleton_sanction"] > 1e-6
    ):
        raise RuntimeError(f"BoundaryVAR masking audit failed: {comparisons}")
    if was_training:
        head.train()
    return {"all_invalid_rejected": True, "maximum_absolute_errors": comparisons}

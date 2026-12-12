from __future__ import annotations

from pathlib import Path

import torch
from transformers import VideoMAEModel

from .features import _local_backbone_identity
from .transforms import VideoTransform
from .video import decode_video


def encode_video_paths(
    paths,
    model: VideoMAEModel,
    transform: VideoTransform,
    num_frames: int,
    device: torch.device,
    view_chunk_size: int | None = None,
) -> torch.Tensor:
    paths = list(paths)
    if not paths:
        raise ValueError("At least one video path is required")
    if view_chunk_size is not None and view_chunk_size < 1:
        raise ValueError("view_chunk_size must be positive when provided")
    hidden_size = int(model.config.hidden_size)
    pixel_values = torch.stack([transform(decode_video(path, num_frames)) for path in paths])
    encoded_chunks = []
    with torch.inference_mode():
        for chunk in pixel_values.split(view_chunk_size or len(paths)):
            output = model(pixel_values=chunk.to(device))
            encoded = output.last_hidden_state.mean(dim=1)
            if encoded.shape[-1] != hidden_size:
                raise ValueError("Backbone hidden size does not match its configuration")
            encoded_chunks.append(encoded.to(dtype=torch.float32).cpu())
    embeddings = torch.cat(encoded_chunks)
    if embeddings.shape != (len(paths), hidden_size):
        raise RuntimeError("Backbone produced an unexpected per-view embedding shape")
    if not torch.isfinite(embeddings).all():
        raise RuntimeError("Backbone produced non-finite embeddings")
    return embeddings


def verify_local_backbone(identity: dict) -> None:
    expected = identity.get("local_sha256")
    if expected is None:
        return
    path = Path(str(identity.get("name", ""))).expanduser()
    if not path.exists():
        raise ValueError("Content-hashed local backbone is unavailable")
    actual = _local_backbone_identity(path.resolve())
    if actual["local_sha256"] != expected:
        raise ValueError("Local backbone content SHA256 differs from the cache/artifact identity")
    recorded_files = identity.get("local_files")
    if recorded_files is not None and recorded_files != actual["local_files"]:
        raise ValueError("Local backbone file hashes differ from the cache/artifact identity")

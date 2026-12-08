from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def decode_video(clip_path: str | Path, num_frames: int) -> list[Image.Image]:
    clip_path = Path(clip_path)
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {clip_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        capture.release()
        raise ValueError(f"Video has no readable frame count: {clip_path}")

    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    try:
        for frame_index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {frame_index}: {clip_path}")
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return frames

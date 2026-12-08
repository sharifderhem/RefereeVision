from __future__ import annotations

import random

import torch
from torchvision import transforms as T
from torchvision.transforms import functional as TF


class VideoTransform:
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]

    def __init__(self, config: dict, is_train: bool) -> None:
        self.is_train = is_train
        self.augmentation = config.get("augmentation", {})
        self.enabled = is_train and self.augmentation.get("enabled", False)
        self.base_transform = T.Compose(
            [
                T.Resize((config["video"]["frame_size"], config["video"]["frame_size"])),
                T.ToTensor(),
                T.Normalize(mean=self.MEAN, std=self.STD),
            ]
        )

    def __call__(self, frames: list) -> torch.Tensor:
        augment = self.augmentation
        flip = (
            self.enabled
            and augment.get("horizontal_flip", False)
            and random.random() < augment.get("horizontal_flip_prob", 0.5)
        )
        jitter = self.enabled and augment.get("color_jitter", False)
        factors = {
            "brightness": self._factor(augment.get("brightness", 0.0)) if jitter else 1.0,
            "contrast": self._factor(augment.get("contrast", 0.0)) if jitter else 1.0,
            "saturation": self._factor(augment.get("saturation", 0.0)) if jitter else 1.0,
            "hue": random.uniform(-augment.get("hue", 0.0), augment.get("hue", 0.0)) if jitter else 0.0,
        }

        processed = []
        for frame in frames:
            if flip:
                frame = TF.hflip(frame)
            if jitter:
                frame = TF.adjust_brightness(frame, factors["brightness"])
                frame = TF.adjust_contrast(frame, factors["contrast"])
                frame = TF.adjust_saturation(frame, factors["saturation"])
                frame = TF.adjust_hue(frame, factors["hue"])
            processed.append(self.base_transform(frame))
        return torch.stack(processed)

    @staticmethod
    def _factor(strength: float) -> float:
        return random.uniform(max(0.0, 1.0 - strength), 1.0 + strength)

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance


def _as_uint8_image(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape H by W by 3")
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        max_value = 1.0 if array.max() <= 1.0 else 255.0
        return np.clip(array / max_value * 255.0, 0, 255).astype(np.uint8)
    return np.clip(array, 0, 255).astype(np.uint8)


@dataclass
class TrainingAugmentation:
    output_size: int = 128
    resize_size: int = 140
    brightness: float = 0.12
    contrast: float = 0.12
    saturation: float = 0.12
    hflip_prob: float = 0.5
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.resize_size < self.output_size:
            raise ValueError("resize_size must be at least output_size")
        if not 0.0 <= self.hflip_prob <= 1.0:
            raise ValueError("hflip_prob must be between zero and one")
        self._rng = np.random.default_rng(self.seed)

    def __call__(
        self, image: Any, action: np.ndarray | None = None
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        image_array = _as_uint8_image(image)
        pil_image = Image.fromarray(image_array, mode="RGB")
        pil_image = pil_image.resize((self.resize_size, self.resize_size), Image.BILINEAR)

        max_offset = self.resize_size - self.output_size
        left = int(self._rng.integers(0, max_offset + 1))
        top = int(self._rng.integers(0, max_offset + 1))
        pil_image = pil_image.crop(
            (left, top, left + self.output_size, top + self.output_size)
        )

        pil_image = self._jitter(pil_image)
        flipped = bool(self._rng.random() < self.hflip_prob)
        if flipped:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)

        out_image = np.asarray(pil_image, dtype=np.uint8)
        if action is None:
            return out_image

        out_action = np.asarray(action, dtype=np.float32).copy()
        if out_action.shape != (4,):
            raise ValueError("Expected action shape four")
        if flipped:
            out_action[0] *= -1.0
        return out_image, out_action

    def _jitter(self, image: Image.Image) -> Image.Image:
        for enhancer_cls, amount in (
            (ImageEnhance.Brightness, self.brightness),
            (ImageEnhance.Contrast, self.contrast),
            (ImageEnhance.Color, self.saturation),
        ):
            if amount <= 0.0:
                continue
            factor = float(self._rng.uniform(1.0 - amount, 1.0 + amount))
            image = enhancer_cls(image).enhance(factor)
        return image


def make_train_transform(seed: int | None = None) -> TrainingAugmentation:
    return TrainingAugmentation(seed=seed)

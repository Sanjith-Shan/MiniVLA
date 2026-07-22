"""Training augmentations for the tabletop demonstrations.

Two things here are less obvious than they look.

A horizontal flip is not a label preserving operation for this dataset. It
correctly negates the x delta, but roughly a quarter of the demonstrations
carry the instruction push the block to the right, and the flipped frame shows
a push to the left while the text still says right. The scene is left to right
symmetric, so the flipped frame is indistinguishable from a genuine one, and
the model ends up trained on two identical looking inputs with the same
instruction and opposite labels. The Bayes optimal x delta under that
augmentation is zero, which destroys the push task rather than regularising it.
The flip therefore rewrites the direction word as well as the action, and the
transform takes the instruction as an argument so it can.

The crop translates, it does not rescale. The previous version resized 128 up
to 140 and cropped back to 128, which magnifies the scene by about nine percent
while leaving the action label untouched. That is a systematic gain error
applied to a controller whose whole job is to output a distance. Reflect
padding followed by a crop of the original size keeps the scale exact and
leaves only the translation, which is harmless because the gripper and the
blocks move together.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance


# Direction words that a horizontal flip inverts. Both members of every pair
# have to be in the tokenizer vocabulary or the rewritten instruction lands on
# the unknown token.
MIRROR_WORDS = {
    "right": "left",
    "left": "right",
}


def mirror_instruction(instruction: str) -> str:
    """Swap left and right in an instruction, preserving everything else."""
    if not instruction:
        return instruction
    parts = instruction.split(" ")
    return " ".join(MIRROR_WORDS.get(part.lower(), part) for part in parts)


def _as_uint8_image(image: Any) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Expected an RGB image with shape H by W by 3")
    if array.dtype == np.uint8:
        return array
    if np.issubdtype(array.dtype, np.floating):
        # A dark image in 0 to 255 has a max well below 1.0 only when it is
        # genuinely a 0 to 1 image, so testing the max is a guess. Range is
        # decided by dtype convention instead. Floating point images are 0 to 1.
        return np.clip(array * 255.0, 0, 255).astype(np.uint8)
    return np.clip(array, 0, 255).astype(np.uint8)


@dataclass
class TrainingAugmentation:
    output_size: int = 128
    max_shift: int = 6
    brightness: float = 0.12
    contrast: float = 0.12
    saturation: float = 0.12
    hflip_prob: float = 0.5
    seed: int | None = None
    _rng: Any = field(default=None, init=False, repr=False)
    _rng_pid: int = field(default=-1, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_shift < 0:
            raise ValueError("max_shift must not be negative")
        if not 0.0 <= self.hflip_prob <= 1.0:
            raise ValueError("hflip_prob must be between zero and one")
        self._rng = np.random.default_rng(self.seed)
        self._rng_pid = -1

    @property
    def rng(self):
        """Return a generator that is distinct in every dataloader worker.

        A dataclass instance holding one generator is forked into every worker,
        and each worker then draws the identical augmentation stream. Reseeding
        per process keeps the streams independent.
        """
        import os

        pid = os.getpid()
        if self._rng_pid != pid:
            base = 0 if self.seed is None else int(self.seed)
            self._rng = np.random.default_rng((base, pid))
            self._rng_pid = pid
        return self._rng

    def __call__(
        self,
        image: Any,
        action: np.ndarray | None = None,
        instruction: str | None = None,
    ):
        rng = self.rng
        image_array = _as_uint8_image(image)
        pil_image = Image.fromarray(image_array, mode="RGB")

        if self.max_shift > 0:
            padded = np.pad(
                np.asarray(pil_image),
                ((self.max_shift, self.max_shift), (self.max_shift, self.max_shift), (0, 0)),
                mode="reflect",
            )
            span = 2 * self.max_shift
            left = int(rng.integers(0, span + 1))
            top = int(rng.integers(0, span + 1))
            cropped = padded[top : top + self.output_size, left : left + self.output_size]
            pil_image = Image.fromarray(cropped, mode="RGB")

        pil_image = self._jitter(pil_image, rng)
        flipped = bool(rng.random() < self.hflip_prob)
        if flipped:
            pil_image = pil_image.transpose(Image.FLIP_LEFT_RIGHT)

        out_image = np.asarray(pil_image, dtype=np.uint8)
        if action is None and instruction is None:
            return out_image

        out_action = None
        if action is not None:
            out_action = np.asarray(action, dtype=np.float32).copy()
            if out_action.shape != (4,):
                raise ValueError("Expected action shape four")
            if flipped:
                out_action[0] *= -1.0

        if instruction is None:
            return out_image, out_action

        out_instruction = mirror_instruction(instruction) if flipped else instruction
        return out_image, out_action, out_instruction

    def _jitter(self, image: Image.Image, rng) -> Image.Image:
        for enhancer_cls, amount in (
            (ImageEnhance.Brightness, self.brightness),
            (ImageEnhance.Contrast, self.contrast),
            (ImageEnhance.Color, self.saturation),
        ):
            if amount <= 0.0:
                continue
            factor = float(rng.uniform(1.0 - amount, 1.0 + amount))
            image = enhancer_cls(image).enhance(factor)
        return image


def make_train_transform(seed: int | None = None) -> TrainingAugmentation:
    return TrainingAugmentation(seed=seed)

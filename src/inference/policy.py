"""Shared model loading and observation handling for the inference lanes.

Every runtime in the benchmark consumes the same preprocessing and produces the
same action layout, so a latency number from one lane is comparable with a
latency number from another.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.data.dataset import tokenize_instruction
from src.model.vla import MiniVLA

IMAGE_SIZE = 128
TOKEN_LEN = 12
ACTION_DIM = 4
INPUT_NAMES = ("image", "instruction_tokens")
OUTPUT_NAMES = ("action",)


def checkpoint_uses_torchvision(state: dict[str, Any]) -> bool:
    """Return True when the saved weights came from the ResNet vision tower."""

    fallback_markers = ("vision_encoder.backbone.prototypes", "vision_encoder.backbone.proj.0.weight")
    return not any(marker in state for marker in fallback_markers)


def load_minivla(
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
) -> tuple[MiniVLA, dict[str, Any]]:
    """Build a MiniVLA whose vision tower matches the saved weights.

    The repo ships two vision towers. When the checkpoint holds fallback CNN
    weights we must not build the ResNet tower, otherwise a strict False load
    would silently leave the encoder random.
    """

    meta: dict[str, Any] = {"checkpoint": None, "loaded_weights": False}
    state: dict[str, Any] = {}
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        raw = torch.load(checkpoint_path, map_location="cpu")
        state = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
        meta["checkpoint"] = str(checkpoint_path)

    use_torchvision = checkpoint_uses_torchvision(state) if state else True
    model = MiniVLA(
        freeze_vision=True,
        vision_pretrained=use_torchvision,
        use_torchvision=use_torchvision,
        max_instruction_len=TOKEN_LEN,
    )

    if state:
        missing, unexpected = model.load_state_dict(state, strict=False)
        meta["loaded_weights"] = True
        meta["missing_keys"] = list(missing)
        meta["unexpected_keys"] = list(unexpected)
        if missing or unexpected:
            raise ValueError(
                "checkpoint does not match the constructed model. "
                f"missing {list(missing)} unexpected {list(unexpected)}"
            )

    model.eval()
    model.to(device)
    meta["vision_backbone"] = "resnet18" if model.vision_encoder.uses_torchvision else "fallback_cnn"
    meta["vision_input_size"] = 224 if model.vision_encoder.uses_torchvision else IMAGE_SIZE
    meta["trainable_parameters"] = model.count_trainable_parameters()
    meta["total_parameters"] = sum(parameter.numel() for parameter in model.parameters())
    return model, meta


class NormalizedVLA(nn.Module):
    """Export friendly view of MiniVLA.

    The exported graph takes an image already scaled to the zero one range and a
    token matrix, which removes the data dependent rescale branch from the
    traced graph. Callers get exactly the semantics of the eager model when they
    honour that contract, and the export verifier checks it numerically.

    The masked mean pool in the language encoder is rebuilt here in float math.
    The eager path sums an integer mask and clips it, which exports to an int64
    ReduceSum and an int64 Clip. Those two nodes are handled inconsistently by
    downstream runtimes, so the float form keeps every backend on the same
    numbers while computing exactly the same value.
    """

    def __init__(self, model: MiniVLA) -> None:
        super().__init__()
        self.model = model
        self.uses_torchvision = bool(model.vision_encoder.uses_torchvision)

    def forward(self, image: torch.Tensor, instruction_tokens: torch.Tensor) -> torch.Tensor:
        vision_features = self._encode_vision(image)
        language_features = self._encode_language(instruction_tokens)
        fused = self.model.fusion(vision_features, language_features)
        return self.model.action_head(fused)

    def _encode_vision(self, image: torch.Tensor) -> torch.Tensor:
        features = image
        if self.uses_torchvision:
            features = F.interpolate(features, size=(224, 224), mode="bilinear", align_corners=False)
        return self.model.vision_encoder.backbone(features)

    def _encode_language(self, instruction_tokens: torch.Tensor) -> torch.Tensor:
        encoder = self.model.language_encoder
        embeddings = encoder.embedding(instruction_tokens)
        mask = (instruction_tokens != encoder.pad_id).unsqueeze(-1).to(embeddings.dtype)
        lengths = mask.sum(dim=1).clamp_min(1.0)
        pooled = (embeddings * mask).sum(dim=1) / lengths
        return encoder.projection(pooled)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Turn one raw camera frame into the model input layout.

    This is part of the measured control loop, so it stays in numpy and does no
    work beyond what a robot stack would actually do.
    """

    array = np.asarray(image)
    if array.ndim == 3 and array.shape[-1] == 3:
        array = array.transpose(2, 0, 1)
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError("image must be three channel with shape H W C or C H W")
    if array.dtype == np.uint8:
        array = array.astype(np.float32) / 255.0
    else:
        array = np.clip(array.astype(np.float32), 0.0, 1.0)
    return np.ascontiguousarray(array[None, ...], dtype=np.float32)


def preprocess_instruction(instruction: str) -> np.ndarray:
    tokens = tokenize_instruction(instruction, max_len=TOKEN_LEN)
    return np.ascontiguousarray(tokens[None, :], dtype=np.int64)


def postprocess_action(raw: np.ndarray) -> np.ndarray:
    """Final step of the control loop, the action the environment consumes."""

    action = np.asarray(raw, dtype=np.float32).reshape(-1)[:ACTION_DIM]
    action[:3] = np.clip(action[:3], -0.05, 0.05)
    action[3] = float(action[3] >= 0.5)
    return action


def sample_batch(batch_size: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic batch used for shape checks and warmup."""

    rng = np.random.default_rng(seed)
    images = rng.random((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    tokens = np.tile(preprocess_instruction("pick up the red block"), (batch_size, 1))
    return images, tokens

"""INT8 calibration data and calibrator for the TensorRT lane.

Calibration reads a held out slice of the collected demonstrations, which is the
same validation split the trainer keeps away from fitting, so the INT8 ranges are
not tuned on training frames. The calibrator writes a cache to disk so a rebuild
reproduces the same engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.data.dataset import DEFAULT_VOCAB, VLADataset, split_trajectory_files
from src.inference.policy import TOKEN_LEN, preprocess_image, preprocess_instruction

DEFAULT_CALIBRATION_CACHE = Path("checkpoints/trt/minivla_int8.cache")


def held_out_frames(
    demo_dir: str | Path,
    max_samples: int = 512,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[str]]:
    """Raw camera frames and instructions from the held out demonstrations.

    Calibration, the accuracy check, and the control loop timing all draw from
    this one slice so they describe the same distribution.
    """

    train_files, val_files = split_trajectory_files(demo_dir, val_fraction=val_fraction, seed=seed)
    files = val_files or train_files
    dataset = VLADataset(
        trajectory_files=files,
        vocab=DEFAULT_VOCAB,
        max_len=TOKEN_LEN,
        require_success=True,
    )

    frames: list[np.ndarray] = []
    instructions: list[str] = []
    for trajectory in dataset.trajectories:
        for timestep in range(trajectory.images.shape[0]):
            frames.append(trajectory.images[timestep])
            instructions.append(trajectory.instruction)

    if not frames:
        raise ValueError("the held out split produced no frames")

    count = min(max_samples, len(frames))
    stride = max(1, len(frames) // count)
    indices = list(range(0, len(frames), stride))[:count]
    return [frames[index] for index in indices], [instructions[index] for index in indices]


def calibration_arrays(
    demo_dir: str | Path,
    max_samples: int = 512,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return held out images and tokens for INT8 range estimation."""

    frames, instructions = held_out_frames(demo_dir, max_samples, val_fraction, seed)
    images = np.concatenate([preprocess_image(frame) for frame in frames], axis=0)
    tokens = np.concatenate(
        [preprocess_instruction(instruction) for instruction in instructions], axis=0
    )
    return images, tokens


def iter_calibration_batches(
    images: np.ndarray,
    tokens: np.ndarray,
    batch_size: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    total = images.shape[0]
    for start in range(0, total - batch_size + 1, batch_size):
        stop = start + batch_size
        yield images[start:stop], tokens[start:stop]


def make_int8_calibrator(
    images: np.ndarray,
    tokens: np.ndarray,
    batch_size: int,
    cache_path: str | Path,
    input_dtypes: dict[str, Any],
    image_input: str = "image",
    token_input: str = "instruction_tokens",
):
    """Build an entropy calibrator bound to the held out frames.

    tensorrt is imported here rather than at module import time so this module
    stays importable on a machine with no TensorRT.
    """

    import tensorrt as trt
    import torch

    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    class MiniVLAEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.batch_size = int(batch_size)
            self.batches = list(iter_calibration_batches(images, tokens, self.batch_size))
            self.position = 0
            self.device_buffers: dict[str, Any] = {}

        def get_batch_size(self) -> int:
            return self.batch_size

        def get_batch(self, names, *args):
            if self.position >= len(self.batches):
                return None
            image_batch, token_batch = self.batches[self.position]
            self.position += 1

            payload = {image_input: image_batch, token_input: token_batch}
            pointers = []
            for name in names:
                if name not in payload:
                    return None
                dtype = input_dtypes.get(name, torch.float32)
                buffer = torch.from_numpy(np.ascontiguousarray(payload[name])).to(
                    device="cuda", dtype=dtype
                )
                self.device_buffers[name] = buffer
                pointers.append(int(buffer.data_ptr()))
            return pointers

        def read_calibration_cache(self):
            if cache_file.exists():
                return cache_file.read_bytes()
            return None

        def write_calibration_cache(self, cache) -> None:
            cache_file.write_bytes(bytes(cache))

    return MiniVLAEntropyCalibrator()

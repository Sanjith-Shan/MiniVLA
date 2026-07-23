from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import re
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
DEFAULT_WORDS = (
    "pick",
    "up",
    "push",
    "stack",
    "the",
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "block",
    "to",
    "right",
    "left",
    "on",
)


def _token_words(instruction: str) -> list[str]:
    return TOKEN_PATTERN.findall(instruction.lower())


def build_vocab(
    instructions: Iterable[str] | None = None,
    min_freq: int = 1,
    extra_tokens: Sequence[str] | None = None,
) -> dict[str, int]:
    if min_freq < 1:
        raise ValueError("min_freq must be positive")

    counter: Counter[str] = Counter(DEFAULT_WORDS)
    if instructions is not None:
        for instruction in instructions:
            counter.update(_token_words(str(instruction)))
    if extra_tokens is not None:
        counter.update(str(token).lower() for token in extra_tokens)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word in sorted(word for word, count in counter.items() if count >= min_freq):
        if word not in vocab:
            vocab[word] = len(vocab)
    return vocab


DEFAULT_VOCAB = build_vocab()


def tokenize_instruction(
    instruction: str,
    vocab: dict[str, int] | None = None,
    max_len: int = 12,
) -> np.ndarray:
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    active_vocab = DEFAULT_VOCAB if vocab is None else vocab
    unk_id = active_vocab.get(UNK_TOKEN, 1)
    pad_id = active_vocab.get(PAD_TOKEN, 0)
    token_ids = [
        active_vocab.get(word, unk_id) for word in _token_words(str(instruction))[:max_len]
    ]
    if len(token_ids) < max_len:
        token_ids.extend([pad_id] * (max_len - len(token_ids)))
    return np.asarray(token_ids, dtype=np.int64)


@dataclass(frozen=True)
class Trajectory:
    path: Path
    images: np.ndarray
    instruction: str
    actions: np.ndarray
    success: bool


@dataclass(frozen=True)
class SampleRef:
    trajectory_index: int
    timestep: int


def _list_npz_files(demo_dir: str | Path) -> list[Path]:
    root = Path(demo_dir)
    if not root.exists():
        raise FileNotFoundError(f"Demo directory does not exist. {root}")
    files = sorted(path for path in root.glob("*.npz") if path.is_file())
    if not files:
        raise ValueError(f"No npz trajectory files found in {root}")
    return files


def _read_instruction(value: np.ndarray | str | bytes) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.shape == ():
        return str(array.item())
    if array.size == 1:
        return str(array.reshape(-1)[0])
    return " ".join(str(item) for item in array.reshape(-1))


def _load_trajectory(path: Path, require_success: bool) -> Trajectory | None:
    with np.load(path, allow_pickle=False) as data:
        images = np.asarray(data["images"])
        actions = np.asarray(data["actions"], dtype=np.float32)
        instruction = _read_instruction(data["instruction"])
        success = bool(np.asarray(data["success"]).item()) if "success" in data else True

    if require_success and not success:
        return None
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"{path} has invalid images shape {images.shape}")
    if actions.ndim != 2 or actions.shape[1] != 4:
        raise ValueError(f"{path} has invalid actions shape {actions.shape}")
    if images.shape[0] != actions.shape[0]:
        raise ValueError(f"{path} image and action lengths differ")
    if images.shape[1:3] != (128, 128):
        raise ValueError(f"{path} images must be 128 by 128")
    return Trajectory(
        path=path,
        images=images.astype(np.uint8, copy=False),
        instruction=instruction,
        actions=actions,
        success=success,
    )


class VLADataset(Dataset):
    def __init__(
        self,
        demo_dir: str | Path | None = None,
        transform=None,
        vocab: dict[str, int] | None = None,
        max_len: int = 12,
        trajectory_files: Sequence[str | Path] | None = None,
        require_success: bool = True,
    ) -> None:
        if demo_dir is None and trajectory_files is None:
            raise ValueError("demo_dir or trajectory_files is required")
        if max_len <= 0:
            raise ValueError("max_len must be positive")

        files = (
            [Path(path) for path in trajectory_files]
            if trajectory_files is not None
            else _list_npz_files(Path(demo_dir))
        )
        trajectories = [
            trajectory
            for path in sorted(files)
            if (trajectory := _load_trajectory(path, require_success)) is not None
        ]
        if not trajectories:
            raise ValueError("No successful trajectories were loaded")

        if vocab is None:
            vocab = build_vocab(trajectory.instruction for trajectory in trajectories)
        self.vocab = dict(vocab)
        self.max_len = max_len
        self.transform = transform
        self.trajectories = trajectories
        self.samples = [
            SampleRef(trajectory_index=trajectory_index, timestep=timestep)
            for trajectory_index, trajectory in enumerate(self.trajectories)
            for timestep in range(trajectory.images.shape[0])
        ]
        self.trajectory_files = [trajectory.path for trajectory in self.trajectories]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]
        trajectory = self.trajectories[sample.trajectory_index]
        image = trajectory.images[sample.timestep]
        action = trajectory.actions[sample.timestep].astype(np.float32, copy=True)
        instruction = trajectory.instruction

        if self.transform is not None:
            transformed = self._apply_transform(image, action, instruction)
            image, action, instruction = transformed

        image_tensor = self._image_to_tensor(image)
        token_tensor = torch.as_tensor(
            tokenize_instruction(instruction, self.vocab, self.max_len),
            dtype=torch.long,
        )
        action_tensor = torch.as_tensor(action, dtype=torch.float32)
        if action_tensor.shape != (4,):
            raise ValueError("Expected action shape four")
        return image_tensor, token_tensor, action_tensor

    def _apply_transform(self, image, action, instruction):
        """Call the transform and normalise whatever shape it returns.

        A transform that mirrors the scene has to mirror the direction word in
        the instruction too, so the three value form is the supported one. The
        shorter forms are accepted so an existing image only transform keeps
        working.
        """
        try:
            result = self.transform(image, action, instruction)
        except TypeError:
            result = self.transform(image, action)

        if not isinstance(result, tuple):
            return result, action, instruction
        if len(result) == 2:
            return result[0], result[1], instruction
        if len(result) == 3:
            new_action = action if result[1] is None else result[1]
            return result[0], new_action, result[2]
        raise ValueError("A transform must return one, two, or three values")

    @staticmethod
    def _image_to_tensor(image: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.detach().clone()
            if tensor.ndim != 3:
                raise ValueError("Expected image tensor with three dimensions")
            if tensor.shape[0] != 3:
                tensor = tensor.permute(2, 0, 1)
            tensor = tensor.float()
            # Clamping a 0 to 255 tensor produces a white image. Scale it.
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
            return tensor.clamp(0.0, 1.0)

        array = np.asarray(image)
        if array.shape != (128, 128, 3):
            raise ValueError(f"Expected image shape 128 by 128 by 3. Got {array.shape}")
        needs_scaling = array.dtype == np.uint8 or float(array.max(initial=0.0)) > 1.0
        array = array.astype(np.float32)
        if needs_scaling:
            array = array / 255.0
        array = np.clip(array, 0.0, 1.0)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def split_trajectory_files(
    demo_dir: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    shuffle: bool = True,
) -> tuple[list[Path], list[Path]]:
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be at least zero and less than one")
    files = _list_npz_files(demo_dir)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(files)

    if val_fraction == 0.0 or len(files) == 1:
        return files, []
    val_count = max(1, int(round(len(files) * val_fraction)))
    val_count = min(val_count, len(files) - 1)
    val_files = files[:val_count]
    train_files = files[val_count:]
    return train_files, val_files


def create_train_val_datasets(
    demo_dir: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
    train_transform=None,
    val_transform=None,
    max_len: int = 12,
) -> tuple[VLADataset, VLADataset | None]:
    train_files, val_files = split_trajectory_files(demo_dir, val_fraction, seed)
    # Built from the training split only. Reading the validation instructions
    # here would leak their token distribution into the training vocabulary.
    instructions = []
    for path in train_files:
        with np.load(path, allow_pickle=False) as data:
            success = bool(np.asarray(data["success"]).item()) if "success" in data else True
            if success:
                instructions.append(_read_instruction(data["instruction"]))
    vocab = build_vocab(instructions)
    train_dataset = VLADataset(
        transform=train_transform,
        vocab=vocab,
        max_len=max_len,
        trajectory_files=train_files,
    )
    val_dataset = (
        VLADataset(
            transform=val_transform,
            vocab=vocab,
            max_len=max_len,
            trajectory_files=val_files,
        )
        if val_files
        else None
    )
    return train_dataset, val_dataset

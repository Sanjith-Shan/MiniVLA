from __future__ import annotations

import numpy as np
import torch

from src.data.augment import TrainingAugmentation
from src.data.collector import collect_demonstrations
from src.data.dataset import (
    PAD_TOKEN,
    VLADataset,
    build_vocab,
    split_trajectory_files,
    tokenize_instruction,
)


class FakeEnv:
    def __init__(self, render: bool = False) -> None:
        self.render = render
        self.step_count = 0
        self.closed = False

    def reset(self, task=None):
        self.step_count = 0
        return {
            "image": np.zeros((128, 128, 3), dtype=np.uint8),
            "instruction": "pick up the red block",
            "policy": lambda obs: np.asarray([0.01, 0.0, 0.0, 1.0], dtype=np.float32),
        }

    def step(self, action):
        self.step_count += 1
        obs = {
            "image": np.full((128, 128, 3), self.step_count, dtype=np.uint8),
            "instruction": "pick up the red block",
            "policy": lambda obs: np.asarray([0.01, 0.0, 0.0, 1.0], dtype=np.float32),
        }
        return obs, 1.0, True, {"success": True}

    def close(self):
        self.closed = True


def _write_demo(path, instruction: str, timesteps: int, success: bool = True) -> None:
    images = np.zeros((timesteps, 128, 128, 3), dtype=np.uint8)
    for timestep in range(timesteps):
        images[timestep, :, :, 0] = timestep * 20
    actions = np.zeros((timesteps, 4), dtype=np.float32)
    actions[:, 0] = np.linspace(-0.02, 0.02, timesteps)
    actions[:, 3] = 1.0
    np.savez_compressed(
        path,
        images=images,
        instruction=np.asarray(instruction),
        actions=actions,
        success=np.asarray(success),
    )


def test_dataset_loads_npz_and_flattens_timesteps(tmp_path):
    _write_demo(tmp_path / "demo_000000.npz", "pick up the red block", 2)
    _write_demo(tmp_path / "demo_000001.npz", "push the blue block to the right", 3)

    dataset = VLADataset(tmp_path)

    assert len(dataset) == 5
    image, tokens, action = dataset[0]
    assert image.shape == (3, 128, 128)
    assert image.dtype == torch.float32
    assert image.min() >= 0.0
    assert image.max() <= 1.0
    assert tokens.shape == (12,)
    assert tokens.dtype == torch.long
    assert action.shape == (4,)
    assert action.dtype == torch.float32


def test_tokenization_vocab_and_padding():
    vocab = build_vocab(["pick up the red block"])
    token_ids = tokenize_instruction("pick up the unknown block", vocab, max_len=12)

    assert token_ids.shape == (12,)
    assert token_ids[0] == vocab["pick"]
    assert token_ids[1] == vocab["up"]
    assert token_ids[-1] == vocab[PAD_TOKEN]


def test_split_uses_trajectory_files_without_leakage(tmp_path):
    for index in range(10):
        _write_demo(tmp_path / f"demo_{index:06d}.npz", "stack red block on blue block", 2)

    train_files, val_files = split_trajectory_files(tmp_path, val_fraction=0.2, seed=7)

    assert train_files
    assert val_files
    assert set(train_files).isdisjoint(set(val_files))
    assert len(train_files) + len(val_files) == 10

    train_dataset = VLADataset(trajectory_files=train_files)
    val_dataset = VLADataset(trajectory_files=val_files, vocab=train_dataset.vocab)
    train_paths = set(train_dataset.trajectory_files)
    val_paths = set(val_dataset.trajectory_files)
    assert train_paths.isdisjoint(val_paths)


def test_training_augmentation_flips_delta_x():
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    action = np.asarray([0.03, 0.01, -0.02, 1.0], dtype=np.float32)
    transform = TrainingAugmentation(
        max_shift=0,
        output_size=128,
        brightness=0.0,
        contrast=0.0,
        saturation=0.0,
        hflip_prob=1.0,
        seed=0,
    )

    out_image, out_action = transform(image, action)

    assert out_image.shape == (128, 128, 3)
    np.testing.assert_allclose(out_action, [-0.03, 0.01, -0.02, 1.0])


def test_collector_saves_successful_trajectory_without_pybullet(tmp_path):
    stats = collect_demonstrations(
        num_demos=1,
        tasks=("pickup",),
        save_dir=tmp_path,
        env_cls=FakeEnv,
        max_steps=3,
    )
    files = list(tmp_path.glob("*.npz"))

    assert stats["collected"] == 1
    assert stats["failed"] == 0
    assert stats["attempts"] == 1
    # Errors are counted by exception type rather than folded into the failure
    # count, so a real bug is distinguishable from a hard task.
    assert stats["errors"] == {}
    assert len(files) == 1
    with np.load(files[0], allow_pickle=False) as data:
        assert data["images"].shape == (1, 128, 128, 3)
        assert data["actions"].shape == (1, 4)
        assert bool(data["success"].item())

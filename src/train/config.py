from dataclasses import dataclass


@dataclass
class TrainConfig:
    batch_size: int = 128
    lr: float = 3e-4
    max_epochs: int = 50
    patience: int = 10
    vision_freeze: bool = True
    num_demos: int = 5000
    seed: int = 42
    val_fraction: float = 0.1
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints"
    # Relative weight on the gripper term. The delta term is already scaled to
    # unit variance per dimension, so a weight of one gives the binary gripper
    # command roughly the same say as the three motion dimensions combined.
    gripper_weight: float = 1.0
    # Gradients are clipped because the normalised delta term is much larger
    # than the old raw MSE and the first few steps can otherwise spike.
    grad_clip: float = 1.0

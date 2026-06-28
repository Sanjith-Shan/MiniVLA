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

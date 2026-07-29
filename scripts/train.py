"""Train MiniVLA on collected demonstrations.

Two paths are available. The default caches the frozen vision features once and
trains only the language, fusion, and action modules, which is numerically the
same computation with the redundant resnet forwards removed. Passing
--augment trains through the image path instead, because an image transform
changes the frame between epochs and a cache would then be stale.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.augment import make_train_transform
from src.data.dataset import create_train_val_datasets
from src.model.vla import MiniVLA
from src.train.cache import cached_datasets
from src.train.config import TrainConfig
from src.train.trainer import count_trainable_parameters, resolve_device, train_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/demos")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--gripper-weight", type=float, default=1.0)
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Train through the image path with augmentation instead of cached features.",
    )
    parser.add_argument(
        "--backbone",
        default="resnet18",
        choices=["resnet18", "resnet18_spatial_softmax", "fallback_cnn", "any"],
        help="Fail loudly if the requested vision backbone is not the one that builds.",
    )
    parser.add_argument(
        "--readout",
        default="avgpool",
        choices=["avgpool", "spatial_softmax"],
        help=(
            "How the frozen feature map is reduced. avgpool answers what is in "
            "the frame, spatial_softmax answers where it is, which is what a "
            "controller needs."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        batch_size=args.batch_size,
        lr=args.lr,
        max_epochs=args.epochs,
        patience=args.patience,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        gripper_weight=args.gripper_weight,
    )

    train_transform = make_train_transform(config.seed) if args.augment else None
    train_dataset, val_dataset = create_train_val_datasets(
        args.data_dir,
        val_fraction=config.val_fraction,
        seed=config.seed,
        train_transform=train_transform,
    )

    require = None if args.backbone == "any" else args.backbone
    model = MiniVLA(
        freeze_vision=config.vision_freeze,
        require_backbone=require,
        readout=args.readout,
    )
    print(f"vision backbone {model.backbone_name}")
    print(f"trainable parameters {count_trainable_parameters(model)}")
    print(f"train transitions {len(train_dataset)} val transitions {len(val_dataset)}")

    device = resolve_device(args.device)
    print(f"device {device}")

    if args.augment:
        datasets = (train_dataset, val_dataset)
        print("training through the image path because augmentation is on")
    else:
        datasets = cached_datasets(model, train_dataset, val_dataset, device, args.batch_size)

    result = train_model(model, datasets, config, device=args.device)

    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    print(f"best checkpoint {result['best_checkpoint']}")
    print(f"best epoch {result['best_epoch']} val loss {result['best_val_loss']:.4f}")
    summary_path = Path(args.checkpoint_dir) / "train_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "best_epoch": result["best_epoch"],
                "best_val_loss": result["best_val_loss"],
                "architecture": result["architecture"],
                "action_statistics": result["action_statistics"],
                "data_dir": args.data_dir,
                "train_transitions": len(train_dataset),
                "val_transitions": len(val_dataset),
                "augmented": bool(args.augment),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

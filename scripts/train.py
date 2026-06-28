import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.augment import make_train_transform
from src.data.dataset import create_train_val_datasets
from src.model.vla import MiniVLA
from src.train.config import TrainConfig
from src.train.trainer import count_trainable_parameters, train_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/demos")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        batch_size=args.batch_size,
        lr=args.lr,
        max_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    dataset = create_train_val_datasets(
        args.data_dir,
        val_fraction=config.val_fraction,
        seed=config.seed,
        train_transform=make_train_transform(config.seed),
    )
    model = MiniVLA(freeze_vision=config.vision_freeze)
    print(f"trainable parameters {count_trainable_parameters(model)}")
    result = train_model(model, dataset, config, device=args.device)
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    print(f"best checkpoint {result['best_checkpoint']}")


if __name__ == "__main__":
    main()

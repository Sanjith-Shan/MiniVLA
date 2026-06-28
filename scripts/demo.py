from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.data.collector import collect_demonstrations
from src.data.dataset import create_train_val_datasets
from src.env.tabletop import TabletopEnv
from src.eval.rollout import evaluate, results_to_markdown, save_results
from src.eval.visualize import record_rollout
from src.model.vla import MiniVLA
from src.train.config import TrainConfig
from src.train.trainer import count_trainable_parameters, train_model


def main() -> None:
    demo_dir = "data/demos_demo_v2"
    Path("checkpoints").mkdir(exist_ok=True)
    Path("videos").mkdir(exist_ok=True)
    existing = len(list(Path(demo_dir).glob("*.npz"))) if Path(demo_dir).exists() else 0
    missing = max(0, 100 - existing)
    if missing:
        collect_demonstrations(num_demos=missing, save_dir=demo_dir, seed=42)

    dataset = create_train_val_datasets(
        demo_dir,
        val_fraction=0.1,
        seed=42,
    )
    model = MiniVLA(freeze_vision=True)
    print(f"trainable parameters {count_trainable_parameters(model)}")
    config = TrainConfig(batch_size=32, max_epochs=30, patience=8, checkpoint_dir="checkpoints")
    result = train_model(model, dataset, config, device="auto")

    checkpoint = torch.load(result["best_checkpoint"], map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    env = TabletopEnv(render=False, seed=42)
    try:
        summary = evaluate(model, env, num_episodes=60, max_steps=50)
        print(results_to_markdown(summary))
        save_results(summary)
        record_rollout(model, env, save_path="videos/demo_rollout.gif")
    finally:
        env.close()


if __name__ == "__main__":
    main()

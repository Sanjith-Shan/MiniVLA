"""End to end demo. Collect, train, then evaluate on held out scenes.

The evaluation seed is deliberately different from the collection seed. Both
used to be 42, and because the environment seeds one generator at construction
and never reseeds it on reset, the evaluation replayed the collection scenes in
order. Fifty nine of sixty evaluation episodes started from an observation that
was byte identical to a training trajectory, so the headline success rate was a
training number wearing an evaluation label.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.data.collector import collect_demonstrations
from src.data.dataset import create_train_val_datasets
from src.env.tabletop import TabletopEnv
from src.eval.baselines import (
    baseline_markdown,
    evaluate_constant_policy,
    evaluate_instruction_only_policy,
    evaluate_random_policy,
    evaluate_scripted_policy,
    instruction_action_table,
)
from src.eval.rollout import evaluate, results_to_markdown, save_results
from src.eval.visualize import record_rollout
from src.model.vla import MiniVLA
from src.train.config import TrainConfig
from src.train.trainer import count_trainable_parameters, train_model

COLLECT_SEED = 42
EVAL_SEED = 20260827
EPISODES = 60
MAX_STEPS = 50


def main() -> None:
    demo_dir = "data/demos_demo_v2"
    Path("checkpoints").mkdir(exist_ok=True)
    Path("videos").mkdir(exist_ok=True)
    existing = len(list(Path(demo_dir).glob("*.npz"))) if Path(demo_dir).exists() else 0
    missing = max(0, 100 - existing)
    if missing:
        collect_demonstrations(num_demos=missing, save_dir=demo_dir, seed=COLLECT_SEED)

    train_dataset, val_dataset = create_train_val_datasets(
        demo_dir,
        val_fraction=0.1,
        seed=COLLECT_SEED,
    )
    model = MiniVLA(freeze_vision=True)
    print(f"vision backbone {model.backbone_name}")
    print(f"trainable parameters {count_trainable_parameters(model)}")

    config = TrainConfig(batch_size=32, max_epochs=30, patience=8, checkpoint_dir="checkpoints")
    result = train_model(model, (train_dataset, val_dataset), config, device="auto")

    checkpoint = torch.load(result["best_checkpoint"], map_location="cpu", weights_only=False)
    # Strict, because a non strict load silently drops every weight whose name
    # does not match and then reports a success table for a partly random net.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    vocab = checkpoint.get("vocab") or train_dataset.vocab

    env = TabletopEnv(render=False, seed=EVAL_SEED)
    try:
        summary = evaluate(
            model,
            env,
            num_episodes=EPISODES,
            max_steps=MAX_STEPS,
            vocab=vocab,
        )
        print("\nLearned policy, held out scenes")
        print(results_to_markdown(summary))
        save_results(summary)

        table = instruction_action_table(train_dataset)
        comparisons = [
            ("Random weights", evaluate_random_policy(
                TabletopEnv(render=False, seed=EVAL_SEED), EPISODES, MAX_STEPS)),
            ("Constant action", evaluate_constant_policy(
                TabletopEnv(render=False, seed=EVAL_SEED), num_episodes=EPISODES, max_steps=MAX_STEPS)),
            ("Instruction only", evaluate_instruction_only_policy(
                TabletopEnv(render=False, seed=EVAL_SEED), table, EPISODES, MAX_STEPS)),
            ("MiniVLA", summary),
            ("Scripted expert", evaluate_scripted_policy(
                TabletopEnv(render=False, seed=EVAL_SEED), EPISODES, MAX_STEPS)),
        ]
        markdown = baseline_markdown(comparisons)
        print("Policy comparison, same held out scenes")
        print(markdown)
        Path("results").mkdir(exist_ok=True)
        Path("results/baselines.md").write_text(markdown, encoding="utf-8")

        record_rollout(model, env, save_path="videos/demo_rollout.gif", vocab=vocab)
    finally:
        env.close()


if __name__ == "__main__":
    main()

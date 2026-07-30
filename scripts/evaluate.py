"""Evaluate a trained policy on held out scenes, against reference policies.

The evaluation seed must differ from the seed used to collect the training
demonstrations. The environment seeds one generator when it is constructed and
never reseeds it on reset, so an evaluation that reuses the collection seed
replays the collection scenes in order and reports a training number.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--data-dir", default="data/demos", help="Used for the instruction only baseline.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20260827, help="Held out evaluation seed.")
    parser.add_argument("--collect-seed", type=int, default=42)
    parser.add_argument("--output", default="results")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.seed == args.collect_seed:
        raise SystemExit(
            "The evaluation seed equals the collection seed, so the evaluation "
            "would replay the training scenes. Choose a different --seed."
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture", {})
    backbone = architecture.get("vision_backbone")
    readout = architecture.get("readout", "avgpool")
    model = MiniVLA(freeze_vision=True, require_backbone=backbone, readout=readout)
    # Strict. A non strict load quietly drops every mismatched weight and then
    # reports a success table for a partly random network.
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    vocab = checkpoint.get("vocab")
    print(f"vision backbone {model.backbone_name}")
    print(f"evaluation seed {args.seed}, collection seed {args.collect_seed}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    env = TabletopEnv(render=False, seed=args.seed)
    try:
        summary = evaluate(
            model,
            env,
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            device=args.device,
            vocab=vocab,
        )
        markdown = results_to_markdown(summary)
        print("\nMiniVLA on held out scenes")
        print(markdown)
        save_results(summary, str(output / "evaluation.md"))

        if args.save_gifs:
            record_rollout(model, env, save_path="videos/eval_rollout.gif",
                           device=args.device, vocab=vocab)
    finally:
        env.close()

    if args.skip_baselines:
        return

    train_dataset, _ = create_train_val_datasets(
        args.data_dir, val_fraction=0.1, seed=args.collect_seed
    )
    table = instruction_action_table(train_dataset)

    def fresh():
        return TabletopEnv(render=False, seed=args.seed)

    rows = [
        ("Random weights", evaluate_random_policy(fresh(), args.episodes, args.max_steps)),
        ("Constant action", evaluate_constant_policy(
            fresh(), num_episodes=args.episodes, max_steps=args.max_steps)),
        ("Instruction only", evaluate_instruction_only_policy(
            fresh(), table, args.episodes, args.max_steps)),
        ("MiniVLA", summary),
        ("Scripted expert", evaluate_scripted_policy(fresh(), args.episodes, args.max_steps)),
    ]
    comparison = baseline_markdown(rows)
    print("Policy comparison on identical held out scenes")
    print(comparison)
    (output / "baselines.md").write_text(comparison, encoding="utf-8")
    (output / "evaluation.json").write_text(
        json.dumps(
            {
                "eval_seed": args.seed,
                "collect_seed": args.collect_seed,
                "episodes": args.episodes,
                "max_steps": args.max_steps,
                "architecture": architecture,
                "rows": summary["rows"],
                "baselines": {label: s["rows"][-1] for label, s in rows},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

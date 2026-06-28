import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.env.tabletop import TabletopEnv
from src.eval.rollout import evaluate, results_to_markdown, save_results
from src.eval.visualize import record_rollout
from src.model.vla import MiniVLA


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--save-gifs", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = MiniVLA()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state, strict=False)
    env = TabletopEnv(render=False)
    try:
        summary = evaluate(model, env, num_episodes=args.episodes, device=args.device)
        print(results_to_markdown(summary))
        save_results(summary)
        if args.save_gifs:
            record_rollout(model, env, save_path="videos/eval_rollout.gif", device=args.device)
    finally:
        env.close()


if __name__ == "__main__":
    main()

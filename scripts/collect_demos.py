from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.collector import collect_demonstrations


def _parse_tasks(value: str) -> list[str]:
    tasks = [item.strip() for item in value.split(",") if item.strip()]
    if not tasks:
        raise argparse.ArgumentTypeError("At least one task is required")
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-demos", type=int, default=5000)
    parser.add_argument("--save-dir", type=Path, default=Path("data/demos"))
    parser.add_argument("--tasks", type=_parse_tasks, default=_parse_tasks("pickup,push,stack"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    def report(collected: int, failed: int) -> None:
        print(
            f"Collected {collected}/{args.num_demos} demos "
            f"({failed} failed attempts filtered)",
            flush=True,
        )

    stats = collect_demonstrations(
        num_demos=args.num_demos,
        tasks=args.tasks,
        save_dir=args.save_dir,
        seed=args.seed,
        max_steps=args.max_steps,
        max_attempts=args.max_attempts,
        render=args.render,
        progress_callback=report,
    )
    if stats["collected"] < args.num_demos:
        print(
            f"Stopped after {stats['attempts']} attempts with "
            f"{stats['collected']}/{args.num_demos} demos collected",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Closed loop evaluation of a trained policy in the tabletop environment.

Three things in here exist because the previous version got them wrong.

Average steps is reported over successful episodes only, which is the right
definition, but a task with no successes used to render as 0.0 steps. A reader
sees 0.0 and thinks the policy finished instantly when it in fact never
finished at all. Missing data now prints as not available.

A success rate over twenty episodes carries an interval roughly eighteen points
wide. Quoting a bare percentage from that many episodes invites a comparison
that the sample size cannot support, so every rate is reported with a Wilson
score interval and the episode count that produced it.

The tokenizer is taken from the checkpoint that trained the policy. Reaching
for a module level default vocabulary means a policy trained on one token
mapping can be evaluated on another, which produces a confident wrong answer
rather than an error.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


NOT_AVAILABLE = "not available"


@dataclass
class EpisodeResult:
    task: str
    success: bool
    steps: int
    instruction: str = ""
    terminated_early: bool = False
    actions: list = field(default_factory=list)


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    The normal approximation breaks down at the extremes, and this evaluation
    produces genuine zeros and near ones. Wilson stays inside zero to one and
    stays sensible when the count is small, which both apply here.
    """
    if trials <= 0:
        return (float("nan"), float("nan"))
    phat = successes / trials
    denominator = 1.0 + z * z / trials
    centre = phat + z * z / (2.0 * trials)
    spread = z * sqrt(phat * (1.0 - phat) / trials + z * z / (4.0 * trials * trials))
    low = (centre - spread) / denominator
    high = (centre + spread) / denominator
    # A proportion cannot be negative. At zero successes the unclamped lower
    # bound goes slightly below zero and prints as -0.0, which reads as a bug.
    return (max(0.0, low), min(1.0, high))


def make_tokenizer(
    vocab: dict[str, int] | None = None,
    max_len: int = 12,
) -> Callable[[str], torch.Tensor]:
    """Build the instruction tokenizer used during evaluation.

    Passing the vocabulary that trained the policy is the supported path. The
    module level default is only correct when the training vocabulary happened
    to match it, which is an assumption rather than a guarantee.
    """
    from src.data.dataset import tokenize_instruction

    def tokenize(instruction: str) -> torch.Tensor:
        ids = tokenize_instruction(instruction, vocab, max_len)
        return torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)

    return tokenize


def _format_task_name(task: Any) -> str:
    name = getattr(task, "name", None)
    if name:
        return str(name)
    return task.__class__.__name__.replace("Task", "")


def evaluate(
    model,
    env,
    num_episodes: int = 100,
    max_steps: int = 50,
    device: str | None = None,
    vocab: dict[str, int] | None = None,
    max_len: int = 12,
    record_actions: bool = False,
):
    resolved = None if device in (None, "auto") else device
    device_obj = torch.device(resolved or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device_obj)
    model.eval()
    tokenize = make_tokenizer(vocab, max_len)
    results: list[EpisodeResult] = []

    with torch.no_grad():
        for _ in range(num_episodes):
            obs = env.reset()
            task = getattr(env, "task", None)
            task_name = _format_task_name(task) if task is not None else "Unknown"
            instruction = str(obs.get("instruction", ""))
            success = False
            terminated_early = False
            steps_taken = max_steps
            recorded: list = []
            for step in range(1, max_steps + 1):
                image = torch.from_numpy(obs["image"]).float().permute(2, 0, 1).unsqueeze(0) / 255.0
                tokens = tokenize(instruction)
                action = model(image.to(device_obj), tokens.to(device_obj)).cpu().numpy()[0]
                if record_actions:
                    recorded.append(action.tolist())
                obs, _, done, info = env.step(action.astype(np.float32))
                # A missing success key must not be read as success. An episode
                # that merely ran out of time reports done as well.
                success = bool(info.get("success", False))
                if success:
                    steps_taken = step
                    break
                if done:
                    steps_taken = step
                    terminated_early = True
                    break
            results.append(
                EpisodeResult(
                    task=task_name,
                    success=success,
                    steps=steps_taken,
                    instruction=instruction,
                    terminated_early=terminated_early,
                    actions=recorded,
                )
            )

    return summarize_results(results)


def _row(task: str, items: list[EpisodeResult]) -> dict[str, Any]:
    successes = [item for item in items if item.success]
    trials = len(items)
    low, high = wilson_interval(len(successes), trials)
    return {
        "task": task,
        "successes": len(successes),
        "episodes": trials,
        "success_rate": len(successes) / trials if trials else float("nan"),
        "ci_low": low,
        "ci_high": high,
        # None rather than zero. There is no average of an empty set and
        # printing 0.0 reads as a measurement that was never made.
        "avg_steps": float(np.mean([item.steps for item in successes])) if successes else None,
    }


def summarize_results(results: list[EpisodeResult]) -> dict[str, Any]:
    grouped: dict[str, list[EpisodeResult]] = defaultdict(list)
    for result in results:
        grouped[result.task].append(result)

    rows = [_row(task, grouped[task]) for task in sorted(grouped)]
    rows.append(_row("Overall", list(results)))
    return {"rows": rows, "episodes": results}


def _fmt_rate(row: dict[str, Any]) -> str:
    if not row["episodes"]:
        return NOT_AVAILABLE
    return f"{row['success_rate'] * 100:.1f}%"


def _fmt_ci(row: dict[str, Any]) -> str:
    if not row["episodes"]:
        return NOT_AVAILABLE
    return f"{row['ci_low'] * 100:.1f} to {row['ci_high'] * 100:.1f}"


def _fmt_steps(row: dict[str, Any]) -> str:
    return NOT_AVAILABLE if row["avg_steps"] is None else f"{row['avg_steps']:.1f}"


def results_to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Task | Success Rate | 95% CI | Successes | Avg Steps | Episodes |",
        "|------|--------------|--------|-----------|-----------|----------|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['task']} | {_fmt_rate(row)} | {_fmt_ci(row)} | "
            f"{row['successes']} | {_fmt_steps(row)} | {row['episodes']} |"
        )
    lines.append("")
    lines.append(
        "Average steps is measured over successful episodes only. A task with "
        "no successes has no average to report and is marked not available."
    )
    return "\n".join(lines) + "\n"


def save_results(summary: dict[str, Any], path: str = "results/evaluation.md") -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(results_to_markdown(summary), encoding="utf-8")

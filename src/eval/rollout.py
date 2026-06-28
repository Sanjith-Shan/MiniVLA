from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass
class EpisodeResult:
    task: str
    success: bool
    steps: int


def _tokenize_instruction(instruction: str) -> torch.Tensor:
    try:
        from src.data.dataset import tokenize_instruction

        return torch.as_tensor(tokenize_instruction(instruction), dtype=torch.long).unsqueeze(0)
    except Exception:
        from src.model.language import tokenize

        return torch.tensor([tokenize(instruction)], dtype=torch.long)


def _format_task_name(task: Any) -> str:
    name = getattr(task, "name", None)
    if name:
        return str(name)
    return task.__class__.__name__.replace("Task", "")


def evaluate(model, env, num_episodes: int = 100, max_steps: int = 50, device: str | None = None):
    resolved = None if device in (None, "auto") else device
    device_obj = torch.device(resolved or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device_obj)
    model.eval()
    results: list[EpisodeResult] = []

    with torch.no_grad():
        for _ in range(num_episodes):
            obs = env.reset()
            task = getattr(env, "task", None)
            task_name = _format_task_name(task) if task is not None else "Unknown"
            success = False
            steps_taken = max_steps
            for step in range(1, max_steps + 1):
                image = torch.from_numpy(obs["image"]).float().permute(2, 0, 1).unsqueeze(0) / 255.0
                tokens = _tokenize_instruction(obs["instruction"])
                action = model(image.to(device_obj), tokens.to(device_obj)).cpu().numpy()[0]
                obs, _, done, info = env.step(action.astype(np.float32))
                success = bool(info.get("success", done))
                if success:
                    steps_taken = step
                    break
            results.append(EpisodeResult(task_name, success, steps_taken))

    return summarize_results(results)


def summarize_results(results: list[EpisodeResult]) -> dict[str, Any]:
    grouped: dict[str, list[EpisodeResult]] = defaultdict(list)
    for result in results:
        grouped[result.task].append(result)

    rows = []
    total_success = 0
    total_steps = []
    for task in sorted(grouped):
        items = grouped[task]
        successes = [item for item in items if item.success]
        total_success += len(successes)
        total_steps.extend([item.steps for item in successes])
        rows.append(
            {
                "task": task,
                "success_rate": len(successes) / max(1, len(items)),
                "avg_steps": float(np.mean([item.steps for item in successes])) if successes else 0.0,
                "episodes": len(items),
            }
        )

    rows.append(
        {
            "task": "Overall",
            "success_rate": total_success / max(1, len(results)),
            "avg_steps": float(np.mean(total_steps)) if total_steps else 0.0,
            "episodes": len(results),
        }
    )
    return {"rows": rows, "episodes": results}


def results_to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Task | Success Rate | Avg Steps | Episodes |",
        "|------|--------------|-----------|----------|",
    ]
    for row in summary["rows"]:
        lines.append(
            f"| {row['task']} | {row['success_rate'] * 100:.1f}% | "
            f"{row['avg_steps']:.1f} | {row['episodes']} |"
        )
    return "\n".join(lines) + "\n"


def save_results(summary: dict[str, Any], path: str = "results/evaluation.md") -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(results_to_markdown(summary), encoding="utf-8")

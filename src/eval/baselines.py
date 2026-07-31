"""Reference policies that bracket the learned policy.

A success rate on its own is not interpretable. Twenty six percent could be a
good result or a broken one, and the only way to tell is to measure what the
same environment gives to a policy that has learned nothing and to a policy
that has been handed the answer.

Four references are provided.

Random weights. A MiniVLA with its initial weights, which measures how much
success the environment hands out for free.

Constant action. A fixed action repeated every step, which catches the case
where the task can be solved without looking at anything.

Instruction only. The mean expert action for the instruction, with the image
discarded. This is the important one. A learned policy that does not beat it is
not using vision at all, whatever its success rate looks like.

Scripted expert. The waypoint controller that generated the training data,
which is the ceiling that imitation learning is trying to reach.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from src.eval.rollout import EpisodeResult, summarize_results


def _task_name(task) -> str:
    name = getattr(task, "name", None)
    if name:
        return str(name)
    return task.__class__.__name__.replace("Task", "")


def _run(env, num_episodes: int, max_steps: int, policy_for_episode):
    results: list[EpisodeResult] = []
    for _ in range(num_episodes):
        obs = env.reset()
        task = getattr(env, "task", None)
        name = _task_name(task) if task is not None else "Unknown"
        instruction = str(obs.get("instruction", ""))
        act = policy_for_episode(env, obs)
        success = False
        steps = max_steps
        for step in range(1, max_steps + 1):
            action = np.asarray(act(obs), dtype=np.float32).reshape(4)
            obs, _, done, info = env.step(action)
            success = bool(info.get("success", False))
            if success:
                steps = step
                break
            if done:
                steps = step
                break
        results.append(EpisodeResult(name, success, steps, instruction))
    return summarize_results(results)


def evaluate_random_policy(env, num_episodes: int = 60, max_steps: int = 50, seed: int = 0):
    """A MiniVLA at initialisation, never trained."""
    from src.model.vla import MiniVLA

    torch.manual_seed(seed)
    model = MiniVLA(freeze_vision=True)
    model.eval()
    from src.eval.rollout import evaluate

    return evaluate(model, env, num_episodes=num_episodes, max_steps=max_steps)


def evaluate_constant_policy(
    env,
    action=(0.0, 0.0, 0.02, 1.0),
    num_episodes: int = 60,
    max_steps: int = 50,
):
    fixed = np.asarray(action, dtype=np.float32)

    def policy_for_episode(_env, _obs):
        return lambda _o: fixed

    return _run(env, num_episodes, max_steps, policy_for_episode)


def instruction_action_table(dataset) -> dict[str, np.ndarray]:
    """Mean expert action per instruction string, taken from the training split."""
    sums: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    counts: dict[str, int] = defaultdict(int)
    for trajectory in dataset.trajectories:
        actions = np.asarray(trajectory.actions, dtype=np.float64)
        sums[trajectory.instruction] += actions.sum(axis=0)
        counts[trajectory.instruction] += actions.shape[0]
    return {key: sums[key] / max(1, counts[key]) for key in sums}


def evaluate_instruction_only_policy(
    env,
    table: dict[str, np.ndarray],
    num_episodes: int = 60,
    max_steps: int = 50,
):
    """Replay the mean expert action for the instruction, ignoring the image.

    This is the floor a vision conditioned policy has to clear to have earned
    the word vision.
    """
    fallback = (
        np.mean(np.stack(list(table.values()), axis=0), axis=0)
        if table
        else np.zeros(4, dtype=np.float64)
    )

    def policy_for_episode(_env, obs):
        mean_action = table.get(str(obs.get("instruction", "")), fallback)
        vector = np.asarray(mean_action, dtype=np.float32)
        return lambda _o: vector

    return _run(env, num_episodes, max_steps, policy_for_episode)


def evaluate_scripted_policy(env, num_episodes: int = 60, max_steps: int = 50):
    """The waypoint controller that produced the demonstrations."""

    def policy_for_episode(inner_env, _obs):
        task = getattr(inner_env, "task", None)
        if task is None or not hasattr(task, "get_scripted_policy"):
            return lambda _o: np.zeros(4, dtype=np.float32)
        return task.get_scripted_policy(inner_env)

    return _run(env, num_episodes, max_steps, policy_for_episode)


def overall_rate(summary) -> float:
    for row in summary["rows"]:
        if row["task"] == "Overall":
            return float(row["success_rate"])
    return float("nan")


def baseline_markdown(rows: list[tuple[str, object]]) -> str:
    """Render a policy comparison table with a per task breakdown.

    The overall number alone hides which task each reference policy wins on,
    and that is the whole point of the comparison. A constant rightward motion
    solves a fair share of push episodes while being useless everywhere else,
    so an aggregate that does not split by task is easy to misread.
    """
    tasks: list[str] = []
    for _, summary in rows:
        for row in summary["rows"]:
            if row["task"] != "Overall" and row["task"] not in tasks:
                tasks.append(row["task"])
    tasks.sort()

    header = "| Policy | " + " | ".join(tasks) + " | Overall | 95% CI |"
    divider = "|--------|" + "|".join(["------"] * len(tasks)) + "|---------|--------|"
    lines = [header, divider]
    for label, summary in rows:
        by_task = {r["task"]: r for r in summary["rows"]}
        cells = []
        for task in tasks:
            row = by_task.get(task)
            cells.append("n/a" if row is None else f"{row['success_rate'] * 100:.1f}%")
        overall = by_task["Overall"]
        lines.append(
            f"| {label} | " + " | ".join(cells) + " | "
            f"{overall['success_rate'] * 100:.1f}% | "
            f"{overall['ci_low'] * 100:.1f} to {overall['ci_high'] * 100:.1f} |"
        )
    return "\n".join(lines) + "\n"

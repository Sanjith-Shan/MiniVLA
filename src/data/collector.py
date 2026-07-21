from __future__ import annotations

from pathlib import Path
import importlib
import random
from typing import Any, Callable, Iterable

import numpy as np


ActionPolicy = Callable[..., np.ndarray]


def _load_default_env_class():
    for module_name in ("src.env", "src.env.tabletop"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        env_cls = getattr(module, "TabletopEnv", None)
        if env_cls is not None:
            return env_cls
    raise ImportError("Could not import TabletopEnv from src.env")


def _load_task_object(task_name: str) -> Any | None:
    try:
        module = importlib.import_module("src.env.tasks")
    except ImportError:
        return None

    get_task = getattr(module, "get_task", None)
    if callable(get_task):
        return get_task(task_name)

    task_map = getattr(module, "TASKS", None)
    if isinstance(task_map, dict) and task_name in task_map:
        value = task_map[task_name]
        return value() if callable(value) else value

    # There used to be a second lookup here that asked the tasks module for
    # PickUp, Push and Stack. The classes are named PickUpTask, PushTask and
    # StackTask, so getattr always returned None and this function never once
    # produced a task object. Every collection run in this repository worked by
    # falling through to the task name instead.
    #
    # Correcting the names revives the path rather than fixing it, and the path
    # is wrong on two counts. It breaks any environment that accepts a task name
    # but not a foreign task instance, and an environment that builds its own
    # task owns that task's random state, so constructing a second one here
    # gives the episode two independent generators. Returning None keeps the
    # working behaviour and says why.
    return None


def _call_reset(env: Any, task_name: str, task_object: Any | None) -> Any:
    for args, kwargs in (
        ((), {"task": task_object if task_object is not None else task_name}),
        ((task_object if task_object is not None else task_name,), {}),
        ((), {"task": task_name}),
        ((), {}),
    ):
        try:
            return env.reset(*args, **kwargs)
        except (TypeError, AttributeError):
            continue
    return env.reset()


def _get_instruction(obs: Any, task_object: Any | None) -> str:
    if isinstance(obs, dict) and "instruction" in obs:
        return str(obs["instruction"])
    if task_object is not None:
        generate = getattr(task_object, "generate_instruction", None)
        if callable(generate):
            return str(generate())
    return ""


def _get_image(obs: Any, env: Any) -> np.ndarray:
    if isinstance(obs, dict) and "image" in obs:
        image = obs["image"]
    else:
        image = env.get_image()
    image_array = np.asarray(image)
    if image_array.shape != (128, 128, 3):
        raise ValueError(f"Expected image shape 128 by 128 by 3. Got {image_array.shape}")
    return image_array.astype(np.uint8, copy=False)


def _get_policy(env: Any, obs: Any, task_object: Any | None) -> ActionPolicy:
    if task_object is not None:
        get_policy = getattr(task_object, "get_scripted_policy", None)
        if callable(get_policy):
            return get_policy(env)
    if isinstance(obs, dict) and callable(obs.get("policy")):
        return obs["policy"]
    get_policy = getattr(env, "get_scripted_policy", None)
    if callable(get_policy):
        return get_policy()
    raise RuntimeError("No scripted policy is available for this task")


def _call_policy(policy: ActionPolicy, env: Any, obs: Any, step_index: int) -> np.ndarray:
    variants = (
        (obs,),
        (env, obs),
        (env, obs, step_index),
        (env,),
        (),
    )
    last_error: Exception | None = None
    for args in variants:
        try:
            action = policy(*args)
            array = np.asarray(action, dtype=np.float32)
            if array.shape != (4,):
                raise ValueError(f"Policy returned invalid action shape {array.shape}")
            return array
        except TypeError as exc:
            last_error = exc
            continue
    if last_error is not None:
        raise last_error
    raise RuntimeError("Policy failed to produce an action")


def _step_env(env: Any, action: np.ndarray) -> tuple[Any, float, bool, dict[str, Any]]:
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated or truncated), dict(info or {})
    obs, reward, done, info = result
    return obs, float(reward), bool(done), dict(info or {})


def _check_success(
    env: Any,
    info: dict[str, Any],
    task_object: Any | None,
    reward: float,
    done: bool,
) -> bool:
    for key in ("success", "is_success", "task_success"):
        if key in info:
            return bool(info[key])

    if task_object is not None:
        check = getattr(task_object, "check_success", None)
        if callable(check):
            return bool(check(env))

    check = getattr(env, "check_success", None)
    if callable(check):
        return bool(check())
    return bool(done and reward > 0.0)


def _next_save_path(save_dir: Path, index: int) -> Path:
    candidate = save_dir / f"demo_{index:06d}.npz"
    while candidate.exists():
        index += 1
        candidate = save_dir / f"demo_{index:06d}.npz"
    return candidate


def _close_env(env: Any) -> None:
    close = getattr(env, "close", None)
    if callable(close):
        close()


def collect_demonstrations(
    num_demos: int = 5000,
    tasks: Iterable[str] = ("pickup", "push", "stack"),
    save_dir: str | Path = "data/demos",
    seed: int = 42,
    max_steps: int = 50,
    max_attempts: int | None = None,
    action_noise: float = 0.0,
    render: bool = False,
    env_cls: type | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, int]:
    if num_demos < 0:
        raise ValueError("num_demos must be non negative")
    if max_steps <= 0:
        raise ValueError("max_steps must be positive")

    task_names = [str(task) for task in tasks]
    if not task_names:
        raise ValueError("At least one task is required")

    save_root = Path(save_dir)
    save_root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    noise_rng = np.random.default_rng(seed)
    if env_cls is None:
        env_cls = _load_default_env_class()
    if max_attempts is None:
        max_attempts = max(num_demos * 10, num_demos)

    try:
        env = env_cls(render=render, seed=seed)
    except TypeError:
        try:
            env = env_cls(render=render)
        except TypeError:
            env = env_cls()

    collected = 0
    failed = 0
    attempts = 0
    consecutive_errors = 0
    error_limit = 25
    error_counts: dict[str, int] = {}
    try:
        while collected < num_demos and attempts < max_attempts:
            attempts += 1
            task_name = rng.choice(task_names)
            task_object = _load_task_object(task_name)
            try:
                obs = _call_reset(env, task_name, task_object)
                task_object = getattr(env, "task", task_object)
                instruction = _get_instruction(obs, task_object)
                policy = _get_policy(env, obs, task_object)

                images = []
                actions = []
                dones = []
                success = False
                for step_index in range(max_steps):
                    image = _get_image(obs, env)
                    action = _call_policy(policy, env, obs, step_index)

                    # Noise injected demonstrations, the DART style fix for
                    # covariate shift. A policy trained only on the expert's own
                    # trajectory sees nothing but states the expert visits, so
                    # its first small error moves it somewhere it has no data
                    # for and the errors compound. Executing a perturbed action
                    # while recording the expert's response to the state that
                    # was actually reached teaches recovery instead.
                    executed = action
                    if action_noise > 0.0:
                        jitter = noise_rng.normal(0.0, action_noise, size=3).astype(np.float32)
                        executed = np.asarray(action, dtype=np.float32).copy()
                        executed[:3] = np.clip(executed[:3] + jitter, -0.05, 0.05)

                    next_obs, reward, done, info = _step_env(env, executed)
                    images.append(image)
                    # The label is always the expert action for the state that
                    # was observed, never the perturbed one that was executed.
                    actions.append(action)
                    success = _check_success(env, info, task_object, reward, done)
                    dones.append(bool(done or success))
                    obs = next_obs
                    if done or success:
                        break

                if success and images:
                    save_path = _next_save_path(save_root, collected)
                    np.savez_compressed(
                        save_path,
                        images=np.stack(images).astype(np.uint8),
                        instruction=np.asarray(instruction),
                        actions=np.stack(actions).astype(np.float32),
                        dones=np.asarray(dones, dtype=np.bool_),
                        success=np.asarray(True),
                        task=np.asarray(task_name),
                    )
                    collected += 1
                    if progress_callback is not None:
                        progress_callback(collected, failed)
                else:
                    failed += 1
                    consecutive_errors = 0
            except Exception as exc:  # noqa: BLE001 counted, surfaced, and re-raised if it never stops
                # A blanket swallow here reported every real error as a policy
                # failure, so an import error or a shape mismatch looked exactly
                # like a hard task. Errors are now counted by type and a run
                # that only ever raises stops instead of returning zero demos.
                failed += 1
                consecutive_errors += 1
                error_counts[type(exc).__name__] = error_counts.get(type(exc).__name__, 0) + 1
                if consecutive_errors >= error_limit:
                    raise RuntimeError(
                        f"Collection failed {consecutive_errors} times in a row. "
                        f"Last error was {type(exc).__name__}. {exc}"
                    ) from exc
                continue
            else:
                consecutive_errors = 0
    finally:
        _close_env(env)

    return {
        "collected": collected,
        "failed": failed,
        "attempts": attempts,
        "errors": error_counts,
    }

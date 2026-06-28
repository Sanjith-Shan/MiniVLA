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

    class_names = {
        "pickup": "PickUp",
        "pick_up": "PickUp",
        "push": "Push",
        "stack": "Stack",
    }
    cls = getattr(module, class_names.get(task_name, ""), None)
    return cls() if callable(cls) else None


def _call_reset(env: Any, task_name: str, task_object: Any | None) -> Any:
    for args, kwargs in (
        ((), {"task": task_object if task_object is not None else task_name}),
        ((task_object if task_object is not None else task_name,), {}),
        ((), {"task": task_name}),
        ((), {}),
    ):
        try:
            return env.reset(*args, **kwargs)
        except TypeError:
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
    np.random.seed(seed)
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
                    next_obs, reward, done, info = _step_env(env, action)
                    images.append(image)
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
            except Exception:
                failed += 1
                continue
    finally:
        _close_env(env)

    return {"collected": collected, "failed": failed, "attempts": attempts}

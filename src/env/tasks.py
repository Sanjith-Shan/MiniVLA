from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np


COLORS = ("red", "blue", "green", "yellow", "orange")


def _rng(seed: int | None = None, rng: random.Random | None = None) -> random.Random:
    return rng if rng is not None else random.Random(seed)


def _choose(rng: random.Random, values: tuple[str, ...]) -> str:
    return values[rng.randrange(len(values))]


def _env_colors(env) -> tuple[str, ...]:
    colors = tuple(getattr(env, "block_colors", COLORS))
    return colors if colors else COLORS


def _delta_action(env, target: np.ndarray, gripper: float) -> np.ndarray:
    current = np.asarray(env.end_effector_position, dtype=np.float32)
    delta = np.asarray(target, dtype=np.float32) - current
    action = np.zeros(4, dtype=np.float32)
    action[:3] = np.clip(delta, -0.05, 0.05)
    action[3] = float(gripper)
    return action


@dataclass
class _Waypoint:
    position: np.ndarray
    gripper: float
    tolerance: float = 0.015
    hold_steps: int = 0


class _WaypointPolicy:
    def __init__(self, waypoints: list[_Waypoint]):
        self.waypoints = waypoints
        self.index = 0
        self.hold_count = 0

    def __call__(self, obs=None) -> np.ndarray:
        env = self.env
        if self.index >= len(self.waypoints):
            final = self.waypoints[-1]
            return _delta_action(env, final.position, final.gripper)

        waypoint = self.waypoints[self.index]
        action = _delta_action(env, waypoint.position, waypoint.gripper)
        distance = np.linalg.norm(env.end_effector_position - waypoint.position)

        if distance <= waypoint.tolerance:
            if self.hold_count >= waypoint.hold_steps:
                self.index += 1
                self.hold_count = 0
            else:
                self.hold_count += 1

        return action

    def bind(self, env) -> "_WaypointPolicy":
        self.env = env
        return self


class BaseTask:
    name = "base"

    def __init__(self, seed: int | None = None, rng: random.Random | None = None):
        self.rng = _rng(seed, rng)

    def reset(self, env) -> None:
        raise NotImplementedError

    def generate_instruction(self) -> str:
        raise NotImplementedError

    def check_success(self, env) -> bool:
        raise NotImplementedError

    def get_scripted_policy(self, env) -> Callable[[dict | None], np.ndarray]:
        raise NotImplementedError


class PickUpTask(BaseTask):
    name = "pickup"

    def __init__(
        self,
        color: str | None = None,
        seed: int | None = None,
        rng: random.Random | None = None,
        lift_height: float = 0.11,
    ):
        super().__init__(seed=seed, rng=rng)
        self.color = color
        self.lift_height = lift_height

    def reset(self, env) -> None:
        if self.color is None:
            self.color = _choose(self.rng, _env_colors(env))

    def generate_instruction(self) -> str:
        return f"pick up the {self.color} block"

    def check_success(self, env) -> bool:
        """The target block is held and lifted clear of the table.

        This used to be two different rules. Without pybullet the bar was a
        height of 0.065 with a grasp, and with pybullet it was the documented
        lift_height of 0.11 with no grasp required at all. That meant the
        published success rate was measured against an easier and undocumented
        criterion than the one in the code, and that a block nudged upward
        without ever being held counted as a successful pick. One rule now
        applies in both modes, and it is the documented one.
        """
        if getattr(env, "grasped_color", None) != self.color:
            return False
        return bool(env.get_block_position(self.color)[2] >= self.lift_height)

    def get_scripted_policy(self, env) -> Callable[[dict | None], np.ndarray]:
        block = env.get_block_position(self.color)
        above = np.array([block[0], block[1], 0.16], dtype=np.float32)
        grasp = np.array([block[0], block[1], 0.045], dtype=np.float32)
        lift = np.array([block[0], block[1], 0.18], dtype=np.float32)
        policy = _WaypointPolicy(
            [
                _Waypoint(above, 0.0),
                _Waypoint(grasp, 0.0),
                _Waypoint(grasp, 1.0, hold_steps=2),
                _Waypoint(lift, 1.0),
            ]
        )
        return policy.bind(env)


class PushTask(BaseTask):
    name = "push"

    def __init__(
        self,
        color: str | None = None,
        seed: int | None = None,
        rng: random.Random | None = None,
        target_delta: float = 0.10,
    ):
        super().__init__(seed=seed, rng=rng)
        self.color = color
        self.target_delta = target_delta
        self.start_x: float | None = None

    def reset(self, env) -> None:
        if self.color is None:
            self.color = _choose(self.rng, _env_colors(env))
        self.start_x = float(env.get_block_position(self.color)[0])

    def generate_instruction(self) -> str:
        return f"push the {self.color} block to the right"

    def check_success(self, env) -> bool:
        current_x = float(env.get_block_position(self.color)[0])
        return self.start_x is not None and current_x - self.start_x >= self.target_delta

    def get_scripted_policy(self, env) -> Callable[[dict | None], np.ndarray]:
        block = env.get_block_position(self.color)
        side_x = max(env.workspace_low[0], block[0] - 0.055)
        side = np.array([side_x, block[1], 0.12], dtype=np.float32)
        low_side = np.array([side_x, block[1], 0.04], dtype=np.float32)
        finish_x = min(env.workspace_high[0], block[0] + 0.18)
        finish = np.array([finish_x, block[1], 0.04], dtype=np.float32)
        policy = _WaypointPolicy(
            [
                _Waypoint(side, 0.0),
                _Waypoint(low_side, 0.0),
                _Waypoint(finish, 0.0, tolerance=0.02),
            ]
        )
        return policy.bind(env)


class StackTask(BaseTask):
    name = "stack"

    def __init__(
        self,
        top_color: str | None = None,
        bottom_color: str | None = None,
        seed: int | None = None,
        rng: random.Random | None = None,
    ):
        super().__init__(seed=seed, rng=rng)
        self.top_color = top_color
        self.bottom_color = bottom_color

    def reset(self, env) -> None:
        colors = _env_colors(env)
        if self.top_color is None:
            self.top_color = _choose(self.rng, colors)
        if self.bottom_color is None:
            choices = tuple(color for color in colors if color != self.top_color)
            self.bottom_color = _choose(self.rng, choices)

    def generate_instruction(self) -> str:
        return f"stack the {self.top_color} block on the {self.bottom_color} block"

    def check_success(self, env) -> bool:
        top = env.get_block_position(self.top_color)
        bottom = env.get_block_position(self.bottom_color)
        xy_close = np.linalg.norm(top[:2] - bottom[:2]) <= 0.045
        height_close = abs(float(top[2] - bottom[2]) - env.block_size) <= 0.018
        return bool(xy_close and height_close)

    def get_scripted_policy(self, env) -> Callable[[dict | None], np.ndarray]:
        top = env.get_block_position(self.top_color)
        bottom = env.get_block_position(self.bottom_color)
        above_top = np.array([top[0], top[1], 0.16], dtype=np.float32)
        grasp = np.array([top[0], top[1], 0.045], dtype=np.float32)
        lift = np.array([top[0], top[1], 0.18], dtype=np.float32)
        above_bottom = np.array([bottom[0], bottom[1], 0.18], dtype=np.float32)
        place = np.array([bottom[0], bottom[1], 0.085], dtype=np.float32)
        policy = _WaypointPolicy(
            [
                _Waypoint(above_top, 0.0),
                _Waypoint(grasp, 0.0),
                _Waypoint(grasp, 1.0, hold_steps=2),
                _Waypoint(lift, 1.0),
                _Waypoint(above_bottom, 1.0),
                _Waypoint(place, 1.0),
                _Waypoint(place, 0.0, hold_steps=2),
                _Waypoint(above_bottom, 0.0),
            ]
        )
        return policy.bind(env)


TASK_REGISTRY = {
    "pick": PickUpTask,
    "pickup": PickUpTask,
    "pick_up": PickUpTask,
    "push": PushTask,
    "stack": StackTask,
}


def make_task(name: str, seed: int | None = None, rng: random.Random | None = None, **kwargs) -> BaseTask:
    key = name.lower()
    if key not in TASK_REGISTRY:
        available = ", ".join(sorted(TASK_REGISTRY))
        raise KeyError(f"unknown task {name}. Available tasks are {available}")
    return TASK_REGISTRY[key](seed=seed, rng=rng, **kwargs)

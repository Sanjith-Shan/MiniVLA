from __future__ import annotations

import random
from typing import Any

import numpy as np

try:
    import pybullet as p
    import pybullet_data
except ImportError:
    p = None
    pybullet_data = None


COLOR_RGBA = {
    "red": (0.9, 0.1, 0.08, 1.0),
    "blue": (0.05, 0.25, 0.9, 1.0),
    "green": (0.05, 0.65, 0.18, 1.0),
    "yellow": (0.95, 0.82, 0.05, 1.0),
    "orange": (0.95, 0.45, 0.05, 1.0),
}


class TabletopEnv:
    action_dim = 4

    def __init__(
        self,
        render: bool = False,
        seed: int | None = None,
        image_size: int = 128,
        max_steps: int = 60,
        block_colors: tuple[str, ...] | None = None,
    ):
        self.render = render
        self.use_pybullet = p is not None and pybullet_data is not None
        self.image_size = int(image_size)
        self.max_steps = int(max_steps)
        self.block_size = 0.04
        self.block_half = self.block_size / 2.0
        self.block_colors = block_colors or ("red", "blue", "green", "yellow", "orange")
        self.workspace_low = np.array([-0.22, -0.22, 0.025], dtype=np.float32)
        self.workspace_high = np.array([0.22, 0.22, 0.28], dtype=np.float32)
        self.start_ee_position = np.array([0.0, -0.18, 0.16], dtype=np.float32)
        self.end_effector_position = self.start_ee_position.copy()
        self.blocks: dict[str, int] = {}
        self.fallback_blocks: dict[str, np.ndarray] = {}
        self.grasped_color: str | None = None
        self.task = None
        self.instruction = ""
        self.step_count = 0
        self.client_id: int | None = None
        self.py_random = random.Random()
        self.np_random = np.random.default_rng()
        self.seed(seed)
        if self.use_pybullet:
            self._connect()
            self._setup_camera()

    def seed(self, seed: int | None = None) -> int | None:
        self.seed_value = seed
        self.py_random = random.Random(seed)
        self.np_random = np.random.default_rng(seed)
        return seed

    def reset(self, task: Any = None, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.seed(seed)

        if self.use_pybullet:
            self._clear_scene()
            self._load_scene()
            self._place_blocks()
        else:
            self.blocks = {}
            self.fallback_blocks = {}
            self._place_blocks_fallback()
        self.end_effector_position = self.start_ee_position.copy()
        self.grasped_color = None
        self.step_count = 0
        self._move_gripper_marker()

        if task is None:
            from .tasks import make_task

            task = make_task(self.py_random.choice(("pickup", "push", "stack")), rng=self.py_random)
        elif isinstance(task, str):
            from .tasks import make_task

            task = make_task(task, rng=self.py_random)

        self.task = task
        if hasattr(self.task, "reset"):
            self.task.reset(self)
        self.instruction = self.task.generate_instruction() if self.task is not None else ""
        return self._observation()

    def step(self, action: np.ndarray | list[float] | tuple[float, ...]):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != self.action_dim:
            raise ValueError("action must have four values")

        delta = np.clip(action[:3], -0.05, 0.05)
        previous = self.end_effector_position.copy()
        self.end_effector_position = np.clip(
            self.end_effector_position + delta,
            self.workspace_low,
            self.workspace_high,
        )
        gripper_closed = bool(action[3] >= 0.5)

        if gripper_closed:
            if self.grasped_color is None:
                self._try_grasp()
            self._move_grasped_block()
        else:
            if self.grasped_color is not None:
                self._release_block()
            else:
                self._push_nearby_blocks(self.end_effector_position - previous)

        self._move_gripper_marker()
        if self.use_pybullet:
            for _ in range(4):
                p.stepSimulation(physicsClientId=self.client_id)

        self.step_count += 1
        success = bool(self.task.check_success(self)) if self.task is not None else False
        done = success or self.step_count >= self.max_steps
        reward = 1.0 if success else 0.0
        info = {"success": success, "step_count": self.step_count}
        return self._observation(), reward, done, info

    def get_image(self) -> np.ndarray:
        if not self.use_pybullet:
            return self._render_fallback_image()
        _, _, rgba, _, _ = p.getCameraImage(
            width=self.image_size,
            height=self.image_size,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.projection_matrix,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.client_id,
        )
        image = np.asarray(rgba, dtype=np.uint8).reshape(self.image_size, self.image_size, 4)
        return np.ascontiguousarray(image[:, :, :3])

    def close(self) -> None:
        if self.use_pybullet and self.client_id is not None and p.isConnected(self.client_id):
            p.disconnect(physicsClientId=self.client_id)
        self.client_id = None

    def get_block_position(self, color: str) -> np.ndarray:
        if not self.use_pybullet:
            if color not in self.fallback_blocks:
                raise KeyError(f"unknown block color {color}")
            return self.fallback_blocks[color].copy()
        if color not in self.blocks:
            raise KeyError(f"unknown block color {color}")
        position, _ = p.getBasePositionAndOrientation(self.blocks[color], physicsClientId=self.client_id)
        return np.asarray(position, dtype=np.float32)

    def set_block_position(self, color: str, position: np.ndarray | list[float] | tuple[float, ...]) -> None:
        if self.use_pybullet and color not in self.blocks:
            raise KeyError(f"unknown block color {color}")
        if not self.use_pybullet and color not in self.fallback_blocks:
            raise KeyError(f"unknown block color {color}")
        pos = np.asarray(position, dtype=np.float32).copy()
        pos[0] = np.clip(pos[0], self.workspace_low[0], self.workspace_high[0])
        pos[1] = np.clip(pos[1], self.workspace_low[1], self.workspace_high[1])
        pos[2] = max(float(pos[2]), self.block_half)
        if not self.use_pybullet:
            self.fallback_blocks[color] = pos
            return
        p.resetBasePositionAndOrientation(
            self.blocks[color],
            pos.tolist(),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )
        p.resetBaseVelocity(
            self.blocks[color],
            linearVelocity=[0.0, 0.0, 0.0],
            angularVelocity=[0.0, 0.0, 0.0],
            physicsClientId=self.client_id,
        )

    def get_block_positions(self) -> dict[str, np.ndarray]:
        return {color: self.get_block_position(color) for color in self.block_colors}

    def _connect(self) -> None:
        mode = p.GUI if self.render else p.DIRECT
        self.client_id = p.connect(mode)
        if self.client_id < 0:
            raise RuntimeError("failed to connect to pybullet")
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        p.setTimeStep(1.0 / 120.0, physicsClientId=self.client_id)
        try:
            p.setPhysicsEngineParameter(
                numSolverIterations=60,
                deterministicOverlappingPairs=1,
                physicsClientId=self.client_id,
            )
        except TypeError:
            p.setPhysicsEngineParameter(
                numSolverIterations=60,
                physicsClientId=self.client_id,
            )

    def _clear_scene(self) -> None:
        p.resetSimulation(physicsClientId=self.client_id)
        p.setGravity(0.0, 0.0, -9.8, physicsClientId=self.client_id)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client_id)
        self.blocks = {}
        self.robot_id = None
        self.table_id = None
        self.gripper_marker_id = None

    def _load_scene(self) -> None:
        p.loadURDF("plane.urdf", [0.0, 0.0, -0.025], physicsClientId=self.client_id)
        table_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.34, 0.34, 0.012],
            physicsClientId=self.client_id,
        )
        table_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.34, 0.34, 0.012],
            rgbaColor=[0.55, 0.55, 0.50, 1.0],
            physicsClientId=self.client_id,
        )
        self.table_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=table_collision,
            baseVisualShapeIndex=table_visual,
            basePosition=[0.0, 0.0, -0.012],
            physicsClientId=self.client_id,
        )
        self._load_robot_visual()
        self._create_gripper_marker()

    def _load_robot_visual(self) -> None:
        try:
            self.robot_id = p.loadURDF(
                "kuka_iiwa/model.urdf",
                [-0.48, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                useFixedBase=True,
                physicsClientId=self.client_id,
            )
        except Exception:
            self.robot_id = None

    def _create_gripper_marker(self) -> None:
        collision = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=0.012,
            physicsClientId=self.client_id,
        )
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.012,
            rgbaColor=[0.02, 0.02, 0.02, 1.0],
            physicsClientId=self.client_id,
        )
        self.gripper_marker_id = p.createMultiBody(
            baseMass=0.0,
            baseCollisionShapeIndex=collision,
            baseVisualShapeIndex=visual,
            basePosition=self.end_effector_position.tolist(),
            physicsClientId=self.client_id,
        )

    def _place_blocks(self) -> None:
        used: list[np.ndarray] = []
        for color in self.block_colors:
            position = self._sample_block_position(used)
            used.append(position)
            collision = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[self.block_half, self.block_half, self.block_half],
                physicsClientId=self.client_id,
            )
            visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[self.block_half, self.block_half, self.block_half],
                rgbaColor=COLOR_RGBA.get(color, (0.8, 0.8, 0.8, 1.0)),
                physicsClientId=self.client_id,
            )
            body = p.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=position.tolist(),
                physicsClientId=self.client_id,
            )
            self.blocks[color] = body

        for _ in range(10):
            p.stepSimulation(physicsClientId=self.client_id)

    def _place_blocks_fallback(self) -> None:
        used: list[np.ndarray] = []
        for color in self.block_colors:
            position = self._sample_block_position(used)
            used.append(position)
            self.fallback_blocks[color] = position.copy()

    def _sample_block_position(self, used: list[np.ndarray]) -> np.ndarray:
        for _ in range(100):
            x = self.np_random.uniform(-0.14, 0.14)
            y = self.np_random.uniform(-0.12, 0.16)
            pos = np.array([x, y, self.block_half], dtype=np.float32)
            if all(np.linalg.norm(pos[:2] - item[:2]) > 0.075 for item in used):
                return pos
        index = len(used)
        x = -0.12 + 0.06 * (index % 5)
        y = -0.08 + 0.08 * (index // 5)
        return np.array([x, y, self.block_half], dtype=np.float32)

    def _try_grasp(self) -> None:
        """Attach the nearest block if the gripper is actually on top of it.

        There used to be a branch here that ran only without pybullet and that
        grabbed the task's own target colour at an xy distance of up to 0.25
        metres. The workspace is 0.44 metres wide, so that test was satisfied
        everywhere on the table and the only real constraint was the height.
        Pickup success then meant the gripper closed at all, not that the policy
        had found the block, and it also let the task hand the policy the answer
        by reading the target colour off the task object. Both modes now use the
        same physical proximity rule.
        """
        best_color = None
        best_distance = 1e9
        for color in self.block_colors:
            pos = self.get_block_position(color)
            xy_distance = np.linalg.norm(pos[:2] - self.end_effector_position[:2])
            z_distance = abs(float(pos[2] - self.end_effector_position[2]))
            if xy_distance < best_distance and xy_distance <= 0.055 and z_distance <= 0.055:
                best_color = color
                best_distance = xy_distance
        self.grasped_color = best_color

    def _move_grasped_block(self) -> None:
        if self.grasped_color is None:
            return
        pos = self.end_effector_position.copy()
        pos[2] = max(float(pos[2] - self.block_half), self.block_half)
        self.set_block_position(self.grasped_color, pos)

    def _release_block(self) -> None:
        color = self.grasped_color
        if color is None:
            return

        pos = self.get_block_position(color)
        support = self._support_block_below(color, pos)
        if support is not None:
            base = self.get_block_position(support)
            pos = np.array([base[0], base[1], base[2] + self.block_size], dtype=np.float32)
        else:
            # Nothing underneath, so the block rests on the table. It used to be
            # left floating at its release height whenever that was above 0.075,
            # because neither mode has gravity, and a block abandoned in mid air
            # kept satisfying the pickup height check forever.
            pos[2] = self.block_half
        self.set_block_position(color, pos)
        self.grasped_color = None

    def _support_block_below(self, color: str, pos: np.ndarray) -> str | None:
        """Find the block this one would land on.

        Two corrections over the original. It returns the nearest candidate
        rather than whichever colour happened to come first in the list, which
        matters as soon as two blocks are within the radius of each other. And
        the candidate has to be below the block being released, so a block
        cannot come to rest on something floating above it.
        """
        if self.end_effector_position[2] > 0.11:
            return None
        best = None
        best_distance = 1e9
        for other in self.block_colors:
            if other == color:
                continue
            other_pos = self.get_block_position(other)
            if float(other_pos[2]) > float(pos[2]):
                continue
            xy_distance = float(np.linalg.norm(pos[:2] - other_pos[:2]))
            if xy_distance <= 0.05 and xy_distance < best_distance:
                best = other
                best_distance = xy_distance
        return best

    def _push_nearby_blocks(self, delta: np.ndarray) -> None:
        if self.end_effector_position[2] > 0.06:
            return
        for color in self.block_colors:
            pos = self.get_block_position(color)
            distance = np.linalg.norm(pos[:2] - self.end_effector_position[:2])
            if distance <= 0.085:
                next_pos = pos.copy()
                next_pos[:2] += delta[:2] * 0.95
                next_pos[2] = self.block_half
                self.set_block_position(color, next_pos)

    def _move_gripper_marker(self) -> None:
        if not self.use_pybullet:
            return
        p.resetBasePositionAndOrientation(
            self.gripper_marker_id,
            self.end_effector_position.tolist(),
            [0.0, 0.0, 0.0, 1.0],
            physicsClientId=self.client_id,
        )

    def _setup_camera(self) -> None:
        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=[0.32, -0.42, 0.42],
            cameraTargetPosition=[0.0, 0.0, 0.0],
            cameraUpVector=[0.0, 0.0, 1.0],
        )
        self.projection_matrix = p.computeProjectionMatrixFOV(
            fov=50.0,
            aspect=1.0,
            nearVal=0.01,
            farVal=2.0,
        )

    def _state(self) -> np.ndarray:
        parts = [self.end_effector_position.astype(np.float32)]
        for color in self.block_colors:
            parts.append(self.get_block_position(color))
        return np.concatenate(parts).astype(np.float32)

    def _observation(self) -> dict[str, Any]:
        return {
            "image": self.get_image(),
            "instruction": self.instruction,
            "state": self._state(),
        }

    def _render_fallback_image(self) -> np.ndarray:
        size = self.image_size
        image = np.full((size, size, 3), 214, dtype=np.uint8)
        border = max(2, size // 32)
        image[:border, :, :] = 150
        image[-border:, :, :] = 150
        image[:, :border, :] = 150
        image[:, -border:, :] = 150

        for color in self.block_colors:
            if color not in self.fallback_blocks:
                continue
            pos = self.fallback_blocks[color]
            cx, cy = self._workspace_to_pixel(pos[0], pos[1])
            radius = max(3, size // 28)
            rgb = np.asarray(COLOR_RGBA.get(color, (0.8, 0.8, 0.8, 1.0))[:3])
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
            if pos[2] > self.block_half + 0.02:
                rgb = np.clip(rgb.astype(np.int16) + 30, 0, 255).astype(np.uint8)
            x0 = max(0, cx - radius)
            x1 = min(size, cx + radius + 1)
            y0 = max(0, cy - radius)
            y1 = min(size, cy + radius + 1)
            image[y0:y1, x0:x1, :] = rgb

        gx, gy = self._workspace_to_pixel(
            self.end_effector_position[0],
            self.end_effector_position[1],
        )
        z_low = float(self.workspace_low[2])
        z_high = float(self.workspace_high[2])
        z_norm = (float(self.end_effector_position[2]) - z_low) / max(1e-6, z_high - z_low)
        radius = max(2, size // 48) + int((1.0 - np.clip(z_norm, 0.0, 1.0)) * max(3, size // 18))

        # The marker is an outline rather than a filled square. It used to be
        # filled, drawn last, and up to nine pixels across, while a block is
        # four, so a carried block sitting at the end effector position was
        # completely hidden behind it. Grasped and not grasped then produced
        # byte identical frames, which makes the grasp state unobservable from
        # a single image and the release action in the stack task impossible to
        # learn. The outline keeps the size cue that encodes height and lets
        # whatever is underneath show through the middle.
        x0 = max(0, gx - radius)
        x1 = min(size, gx + radius + 1)
        y0 = max(0, gy - radius)
        y1 = min(size, gy + radius + 1)
        thickness = max(1, size // 64)
        marker = np.array([20, 20, 20], dtype=np.uint8)
        image[y0 : min(y1, y0 + thickness), x0:x1, :] = marker
        image[max(y0, y1 - thickness) : y1, x0:x1, :] = marker
        image[y0:y1, x0 : min(x1, x0 + thickness), :] = marker
        image[y0:y1, max(x0, x1 - thickness) : x1, :] = marker
        return image

    def _workspace_to_pixel(self, x: float, y: float) -> tuple[int, int]:
        x_norm = (float(x) - float(self.workspace_low[0])) / (
            float(self.workspace_high[0]) - float(self.workspace_low[0])
        )
        y_norm = (float(y) - float(self.workspace_low[1])) / (
            float(self.workspace_high[1]) - float(self.workspace_low[1])
        )
        px = int(np.clip(x_norm, 0.0, 1.0) * (self.image_size - 1))
        py = int((1.0 - np.clip(y_norm, 0.0, 1.0)) * (self.image_size - 1))
        return px, py

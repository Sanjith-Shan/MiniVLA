import numpy as np
import pytest

pytest.importorskip("pybullet")
pytest.importorskip("pybullet_data")

from src.env import PickUpTask, PushTask, StackTask, TabletopEnv, make_task


def _run_policy(env, task, max_steps=60):
    obs = env.reset(task=task)
    policy = task.get_scripted_policy(env)
    done = False
    info = {"success": False}
    for _ in range(max_steps):
        action = policy(obs)
        obs, reward, done, info = env.step(action)
        assert obs["image"].shape == (128, 128, 3)
        assert obs["state"].ndim == 1
        assert np.asarray(action).shape == (4,)
        if done:
            break
    return bool(info["success"])


def test_environment_reset_and_step_shapes():
    env = TabletopEnv(render=False, seed=7)
    try:
        obs = env.reset(task=PickUpTask(color="red"))
        assert obs["image"].shape == (128, 128, 3)
        assert obs["image"].dtype == np.uint8
        assert obs["instruction"] == "pick up the red block"
        assert obs["state"].shape == (3 + 3 * len(env.block_colors),)
        assert env.action_dim == 4

        next_obs, reward, done, info = env.step(np.zeros(env.action_dim, dtype=np.float32))
        assert next_obs["image"].shape == (128, 128, 3)
        assert isinstance(reward, float)
        assert isinstance(done, bool)
        assert set(info) == {"success", "step_count"}
    finally:
        env.close()


def test_get_image_returns_rgb_array():
    env = TabletopEnv(render=False, seed=9)
    try:
        env.reset(task=PushTask(color="blue"))
        image = env.get_image()
        assert image.shape == (128, 128, 3)
        assert image.dtype == np.uint8
    finally:
        env.close()


def test_reset_is_deterministic_with_seed():
    env_a = TabletopEnv(render=False, seed=11)
    env_b = TabletopEnv(render=False, seed=11)
    try:
        obs_a = env_a.reset(task=StackTask(top_color="red", bottom_color="blue"))
        obs_b = env_b.reset(task=StackTask(top_color="red", bottom_color="blue"))
        assert obs_a["instruction"] == obs_b["instruction"]
        for color in env_a.block_colors:
            np.testing.assert_allclose(
                env_a.get_block_position(color),
                env_b.get_block_position(color),
                atol=1e-6,
            )
    finally:
        env_a.close()
        env_b.close()


def test_task_factory_and_block_helpers():
    env = TabletopEnv(render=False, seed=13)
    try:
        task = make_task("pickup", color="green", seed=13)
        obs = env.reset(task=task)
        assert isinstance(task, PickUpTask)
        assert obs["instruction"] == "pick up the green block"
        before = env.get_block_position("green")
        env.set_block_position("green", before + np.array([0.01, 0.0, 0.03], dtype=np.float32))
        after = env.get_block_position("green")
        assert after[2] > before[2]
        assert "green" in env.get_block_positions()
    finally:
        env.close()


def test_scripted_policies_reach_success_more_than_half_the_time():
    attempts = [
        PickUpTask(color="red", seed=21),
        PickUpTask(color="blue", seed=22),
        PushTask(color="green", seed=23),
        PushTask(color="yellow", seed=24),
        StackTask(top_color="red", bottom_color="blue", seed=25),
        StackTask(top_color="green", bottom_color="orange", seed=26),
    ]
    successes = 0
    env = TabletopEnv(render=False, seed=21)
    try:
        for index, task in enumerate(attempts):
            env.seed(100 + index)
            successes += int(_run_policy(env, task))
    finally:
        env.close()

    assert successes / len(attempts) > 0.5

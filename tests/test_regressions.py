"""Tests for defects that shipped once and must not ship again.

Each test names the failure it guards. A test that passes whatever the code
does is worse than no test, because it reports coverage it does not have.
"""

import numpy as np
import pytest
import torch

from src.data.augment import TrainingAugmentation, mirror_instruction
from src.data.dataset import DEFAULT_VOCAB, VLADataset, build_vocab, tokenize_instruction
from src.env.tabletop import TabletopEnv
from src.eval.rollout import EpisodeResult, results_to_markdown, summarize_results, wilson_interval
from src.model.vla import MiniVLA
from src.train.losses import VLALoss, action_statistics


class _FakeTrajectoryDataset:
    """Minimal stand in exposing the attributes action_statistics reads."""

    def __init__(self, actions):
        self.trajectories = [type("T", (), {"actions": np.asarray(actions, dtype=np.float32)})()]


def test_loss_does_not_let_the_gripper_swamp_the_deltas():
    """The original plain MSE put about 99 percent of the loss on the gripper.

    Deltas have a variance near 5e-4 and the binary gripper near 0.24, so an
    unweighted MSE over all four dimensions starves the motion head. The scaled
    loss must give the delta term a comparable share.
    """
    rng = np.random.default_rng(0)
    n = 512
    actions = np.zeros((n, 4), dtype=np.float32)
    actions[:, :3] = rng.normal(0.0, 0.022, size=(n, 3))
    actions[:, 3] = rng.integers(0, 2, size=n)
    target = torch.from_numpy(actions)

    # The mean action. This is what a regressor collapses to when one dimension
    # dominates the loss, and it is exactly what the shipped checkpoint did.
    prediction = target.mean(dim=0, keepdim=True).repeat(n, 1)

    plain = torch.nn.functional.mse_loss(prediction, target, reduction="none").mean(dim=0)
    delta_share_plain = float(plain[:3].sum() / plain.sum())
    assert delta_share_plain < 0.02, "precondition, the raw loss is dominated by the gripper"

    stats = action_statistics(_FakeTrajectoryDataset(actions))
    loss_fn = VLALoss(stats.delta_std, gripper_weight=1.0)
    _, parts = loss_fn(prediction, target)
    # Under the scaled loss the same mean prediction costs about one unit per
    # delta dimension, so the motion stream is no longer invisible.
    assert parts["delta"] > 0.5
    assert parts["delta"] > 0.25 * parts["gripper"]


def test_action_statistics_floors_a_degenerate_dimension():
    """A dimension that never moves must not divide by something near zero."""
    actions = np.zeros((32, 4), dtype=np.float32)
    actions[:, 1] = 0.02
    stats = action_statistics(_FakeTrajectoryDataset(actions))
    assert min(stats.delta_std) >= 1e-3


def test_hflip_mirrors_the_instruction_and_the_x_delta_together():
    """Flipping the frame without rewriting the word made right mean both ways.

    A quarter of the demonstrations say push the block to the right. The scene
    is left to right symmetric, so a flipped frame is in distribution and the
    model saw the same instruction with opposite x labels.
    """
    augment = TrainingAugmentation(hflip_prob=1.0, brightness=0.0, contrast=0.0,
                                   saturation=0.0, max_shift=0, seed=0)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    action = np.array([0.03, 0.0, 0.0, 1.0], dtype=np.float32)
    _, out_action, out_instruction = augment(image, action, "push the red block to the right")
    assert out_action[0] == pytest.approx(-0.03)
    assert "left" in out_instruction
    assert "right" not in out_instruction


def test_no_flip_leaves_the_instruction_alone():
    augment = TrainingAugmentation(hflip_prob=0.0, brightness=0.0, contrast=0.0,
                                   saturation=0.0, max_shift=0, seed=0)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    action = np.array([0.03, 0.0, 0.0, 1.0], dtype=np.float32)
    _, out_action, out_instruction = augment(image, action, "push the red block to the right")
    assert out_action[0] == pytest.approx(0.03)
    assert out_instruction == "push the red block to the right"


def test_mirror_word_is_in_the_vocabulary():
    """A mirrored instruction that lands on the unknown token is a silent bug."""
    assert "left" in DEFAULT_VOCAB
    assert "right" in DEFAULT_VOCAB
    ids = tokenize_instruction(mirror_instruction("push the red block to the right"))
    assert DEFAULT_VOCAB["<unk>"] not in ids.tolist()


def test_augmentation_does_not_rescale_the_scene():
    """Resizing 128 up to 140 and cropping back magnified the scene by nine percent.

    The action label is a distance, so a scale change is a systematic gain error.
    A single bright pixel must keep its distance from a second one.
    """
    augment = TrainingAugmentation(hflip_prob=0.0, brightness=0.0, contrast=0.0,
                                   saturation=0.0, max_shift=0, seed=1)
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    image[40, 40] = 255
    image[40, 80] = 255
    out = augment(image)
    columns = np.where(out[:, :, 0].max(axis=0) > 128)[0]
    assert len(columns) == 2
    assert int(columns[1] - columns[0]) == 40


def test_uint8_image_tensor_is_scaled_not_clamped():
    """A 0 to 255 tensor used to be clamped, producing an all white frame."""
    tensor = torch.full((3, 128, 128), 255, dtype=torch.uint8)
    out = VLADataset._image_to_tensor(tensor)
    assert float(out.max()) == pytest.approx(1.0)
    assert float(out.min()) == pytest.approx(1.0)

    grey = torch.full((3, 128, 128), 128, dtype=torch.uint8)
    out_grey = VLADataset._image_to_tensor(grey)
    assert float(out_grey.max()) == pytest.approx(128 / 255.0, abs=1e-4)


def test_freeze_vision_is_honoured_for_every_backbone():
    """The freeze flag was anded with a torchvision check, so the fallback trained."""
    model = MiniVLA(freeze_vision=True, use_torchvision=False)
    assert model.backbone_name == "fallback_cnn"
    assert not any(p.requires_grad for p in model.vision_encoder.parameters())


def test_requesting_a_backbone_that_did_not_build_raises():
    """Training on one backbone and evaluating on the other was a silent failure."""
    with pytest.raises(RuntimeError):
        MiniVLA(use_torchvision=False, require_backbone="resnet18")


def test_avg_steps_is_not_reported_as_zero_when_nothing_succeeded():
    """A task with no successes rendered as 0.0 steps, which reads as instant."""
    results = [EpisodeResult("Push", False, 50), EpisodeResult("Push", False, 50)]
    summary = summarize_results(results)
    push = next(row for row in summary["rows"] if row["task"] == "Push")
    assert push["avg_steps"] is None
    assert "not available" in results_to_markdown(summary)


def test_wilson_interval_brackets_the_estimate_and_stays_in_range():
    low, high = wilson_interval(16, 20)
    assert 0.0 <= low < 0.8 < high <= 1.0
    zero_low, zero_high = wilson_interval(0, 20)
    assert zero_low == pytest.approx(0.0, abs=1e-9)
    assert zero_high > 0.0


def test_grasp_requires_the_gripper_to_be_near_the_block():
    """The fallback branch grabbed the target from up to 0.25 m away.

    The workspace is 0.44 m wide, so that test was satisfied everywhere and
    pickup success never required the policy to find the block.
    """
    env = TabletopEnv(render=False, seed=3)
    try:
        env.reset(task="pickup")
        color = env.block_colors[0]
        block = env.get_block_position(color)

        # Directly above the block, close enough to grasp.
        env.end_effector_position = np.array(
            [block[0], block[1], float(block[2]) + 0.03], dtype=np.float32
        )
        env._try_grasp()
        assert env.grasped_color == color

        # Far away in xy at the same height. This used to succeed.
        env.grasped_color = None
        env.end_effector_position = np.array(
            [block[0] + 0.20, block[1], float(block[2]) + 0.03], dtype=np.float32
        )
        env._try_grasp()
        assert env.grasped_color is None
    finally:
        env.close()


def test_released_block_does_not_hover():
    """A block released in mid air stayed there and kept scoring pickup success."""
    env = TabletopEnv(render=False, seed=5)
    try:
        env.reset(task="pickup")
        color = env.block_colors[0]
        env.grasped_color = color
        env.set_block_position(color, np.array([0.0, 0.0, 0.18], dtype=np.float32))
        env.end_effector_position = np.array([0.0, 0.0, 0.20], dtype=np.float32)
        env._release_block()
        assert float(env.get_block_position(color)[2]) == pytest.approx(env.block_half, abs=1e-5)
    finally:
        env.close()


def test_scripted_policies_are_a_usable_expert():
    """The demonstrations are only worth imitating if the expert actually works."""
    env = TabletopEnv(render=False, seed=11)
    successes = 0
    episodes = 24
    try:
        for _ in range(episodes):
            obs = env.reset()
            policy = env.task.get_scripted_policy(env)
            for _ in range(60):
                action = np.asarray(policy(obs), dtype=np.float32).reshape(4)
                obs, _, done, info = env.step(action)
                if info.get("success"):
                    successes += 1
                    break
                if done:
                    break
    finally:
        env.close()
    assert successes / episodes > 0.5


def test_vocabulary_is_built_from_the_training_split_only():
    """Reading the validation instructions leaked their tokens into training."""
    train_only = build_vocab(["pick up the red block"])
    assert "purple" not in train_only


def test_a_held_block_is_visible_in_the_observation():
    """The gripper marker used to be filled and drawn over the carried block.

    A block being held sits at the end effector position, and the filled marker
    was wider than the block, so the frame was byte identical whether or not a
    block was grasped. Descending to grasp and descending to release then looked
    the same while carrying opposite gripper labels, which makes the stack task
    unlearnable from a single frame.
    """
    from src.env.tabletop import COLOR_RGBA

    env = TabletopEnv(render=False, seed=1)
    try:
        env.reset(task="pickup")
        color = env.block_colors[0]
        block = env.get_block_position(color)
        base = np.clip(np.asarray(COLOR_RGBA[color][:3]) * 255, 0, 255).astype(np.int16)

        def target_pixels(image):
            values = image.astype(np.int16)
            plain = np.abs(values - base).sum(axis=2) < 40
            lifted = np.abs(values - np.clip(base + 30, 0, 255)).sum(axis=2) < 40
            return int((plain | lifted).sum())

        env.end_effector_position = np.array(
            [block[0], block[1], float(block[2]) + 0.03], dtype=np.float32
        )
        env._try_grasp()
        assert env.grasped_color == color

        for height in (0.14, 0.12, 0.10, 0.08, 0.06):
            env.end_effector_position = np.array(
                [block[0], block[1], height], dtype=np.float32
            )
            env._move_grasped_block()
            assert target_pixels(env.get_image()) > 0, f"held block hidden at z {height}"
    finally:
        env.close()


def test_pickup_success_uses_one_rule_in_both_modes():
    """The bar used to be 0.065 without pybullet and 0.11 with it.

    A published success rate measured against an easier, undocumented threshold
    is not the number the code says it is.
    """
    env = TabletopEnv(render=False, seed=2)
    try:
        env.reset(task="pickup")
        task = env.task
        color = task.color

        # Held but not lifted high enough.
        env.grasped_color = color
        env.set_block_position(color, np.array([0.0, 0.0, 0.08], dtype=np.float32))
        assert task.check_success(env) is False

        # Held and lifted past the documented lift height.
        env.set_block_position(color, np.array([0.0, 0.0, 0.12], dtype=np.float32))
        assert task.check_success(env) is True

        # High enough but never grasped is not a pick.
        env.grasped_color = None
        assert task.check_success(env) is False
    finally:
        env.close()

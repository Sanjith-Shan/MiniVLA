"""Loss for the MiniVLA action head.

The action vector mixes two quantities that live on completely different scales.
The first three entries are Cartesian end effector deltas bounded to plus or
minus 0.05 metres, so their variance across a demonstration set is around 5e-4.
The fourth entry is a binary gripper command, so its variance is around 0.24.

A plain MSE over all four entries therefore puts roughly 99 percent of the loss
and 99 percent of the gradient on the gripper bit. The delta head receives
almost no learning signal, early stopping selects on gripper entropy alone, and
the resulting policy emits a near constant action. That is the failure this
module exists to prevent.

The fix is to score each stream in its own natural units. Deltas are divided by
their per dimension training standard deviation before the squared error, which
puts all three on a comparable footing. The gripper is scored with binary cross
entropy, which is the correct likelihood for a Bernoulli target and is already
what the sigmoid output parameterises.

The model forward signature is deliberately untouched. The action head still
emits physical metres and a probability, so an exported ONNX graph keeps the
same semantics and no consumer of the model has to denormalise anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


MIN_DELTA_STD = 1e-3


@dataclass(frozen=True)
class ActionStatistics:
    """Per dimension statistics of the expert action distribution."""

    delta_mean: tuple[float, float, float]
    delta_std: tuple[float, float, float]
    gripper_mean: float
    sample_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "delta_mean": list(self.delta_mean),
            "delta_std": list(self.delta_std),
            "gripper_mean": float(self.gripper_mean),
            "sample_count": int(self.sample_count),
        }

    @classmethod
    def from_dict(cls, record: dict[str, object]) -> "ActionStatistics":
        delta_mean = tuple(float(v) for v in record["delta_mean"])  # type: ignore[index]
        delta_std = tuple(float(v) for v in record["delta_std"])  # type: ignore[index]
        return cls(
            delta_mean=delta_mean,  # type: ignore[arg-type]
            delta_std=delta_std,  # type: ignore[arg-type]
            gripper_mean=float(record["gripper_mean"]),  # type: ignore[index]
            sample_count=int(record["sample_count"]),  # type: ignore[index]
        )


def action_statistics(dataset) -> ActionStatistics:
    """Collect action statistics from a dataset.

    Only the training split should ever be passed here. Fitting the scale on
    validation or evaluation data leaks the target distribution into training.

    The standard deviation is floored at MIN_DELTA_STD. A dimension that never
    moves in the demonstrations would otherwise divide by something very close
    to zero and dominate the loss for no reason.
    """
    actions = _stack_actions(dataset)
    if actions.size == 0:
        raise ValueError("Cannot compute action statistics from an empty dataset")

    deltas = actions[:, :3]
    gripper = actions[:, 3]
    std = np.maximum(deltas.std(axis=0), MIN_DELTA_STD)
    return ActionStatistics(
        delta_mean=tuple(float(v) for v in deltas.mean(axis=0)),  # type: ignore[arg-type]
        delta_std=tuple(float(v) for v in std),  # type: ignore[arg-type]
        gripper_mean=float(gripper.mean()),
        sample_count=int(actions.shape[0]),
    )


def _stack_actions(dataset) -> np.ndarray:
    """Read every action out of a dataset without running the image transform.

    Iterating the dataset directly would decode and augment every image, which
    is slow and pointless when only the action is needed. Datasets that expose
    their trajectories are read straight from the trajectory arrays instead.
    """
    cached = getattr(dataset, "cached", None)
    if cached is not None:
        return np.asarray(cached.actions, dtype=np.float64)

    trajectories = getattr(dataset, "trajectories", None)
    if trajectories is not None:
        parts = [np.asarray(t.actions, dtype=np.float64) for t in trajectories]
        return np.concatenate(parts, axis=0) if parts else np.empty((0, 4))

    rows = []
    for index in range(len(dataset)):
        item = dataset[index]
        action = item[2] if isinstance(item, (tuple, list)) else item["action"]
        rows.append(np.asarray(action, dtype=np.float64).reshape(-1))
    return np.stack(rows, axis=0) if rows else np.empty((0, 4))


class VLALoss(nn.Module):
    """Scale aware loss over the four dimensional MiniVLA action.

    The reported total is delta_term plus gripper_weight times gripper_term.
    Both terms are also returned separately so a training log can show which
    stream is actually improving. Watching only the sum is how the original
    imbalance stayed invisible for so long.
    """

    def __init__(
        self,
        delta_std: tuple[float, float, float] | np.ndarray | torch.Tensor,
        gripper_weight: float = 1.0,
    ) -> None:
        super().__init__()
        std = torch.as_tensor(delta_std, dtype=torch.float32).reshape(-1)
        if std.numel() != 3:
            raise ValueError("delta_std must have three entries")
        if bool((std <= 0).any()):
            raise ValueError("delta_std entries must be positive")
        self.register_buffer("delta_std", std)
        self.gripper_weight = float(gripper_weight)
        self._bce = nn.BCELoss()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have the same shape")
        if prediction.shape[-1] != 4:
            raise ValueError("actions must have four entries")

        std = self.delta_std.to(prediction.device)
        delta_error = (prediction[:, :3] - target[:, :3]) / std
        delta_term = delta_error.pow(2).mean()

        gripper_pred = prediction[:, 3].clamp(1e-6, 1.0 - 1e-6)
        gripper_term = self._bce(gripper_pred, target[:, 3].clamp(0.0, 1.0))

        total = delta_term + self.gripper_weight * gripper_term
        parts = {
            "delta": float(delta_term.detach()),
            "gripper": float(gripper_term.detach()),
        }
        return total, parts


def raw_action_mse(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Per dimension MSE in physical units, for reporting only.

    This is the number that is comparable across runs and against the
    variance of the targets. It never drives a gradient.
    """
    with torch.no_grad():
        squared = (prediction - target).pow(2).mean(dim=0)
    names = ("dx", "dy", "dz", "gripper")
    return {name: float(squared[i]) for i, name in enumerate(names)}

from __future__ import annotations

import torch
from torch import nn


class ActionHead(nn.Module):
    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 128,
        action_dim: int = 4,
        max_delta: float = 0.05,
    ) -> None:
        super().__init__()
        if action_dim != 4:
            raise ValueError("MiniVLA action_dim must be 4")
        self.max_delta = max_delta
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        raw = self.net(features)
        delta = torch.tanh(raw[:, :3]) * self.max_delta
        gripper = torch.sigmoid(raw[:, 3:4])
        return torch.cat([delta, gripper], dim=-1)

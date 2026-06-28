from __future__ import annotations

import torch
from torch import nn


class MultimodalFusion(nn.Module):
    def __init__(
        self,
        vision_dim: int = 512,
        language_dim: int = 128,
        fusion_dim: int = 256,
    ) -> None:
        super().__init__()
        self.output_dim = fusion_dim
        self.net = nn.Sequential(
            nn.Linear(vision_dim + language_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, vision_features: torch.Tensor, language_features: torch.Tensor) -> torch.Tensor:
        if vision_features.ndim != 2 or language_features.ndim != 2:
            raise ValueError("features must have shape B D")
        if vision_features.shape[0] != language_features.shape[0]:
            raise ValueError("feature batches must match")
        return self.net(torch.cat([vision_features, language_features], dim=-1))

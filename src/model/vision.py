from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torch.nn import functional as F


class FallbackCNN(nn.Module):
    def __init__(self, output_dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(18, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, output_dim),
        )
        self.output_dim = output_dim
        prototypes = torch.tensor(
            [
                [0.90, 0.10, 0.08],
                [0.05, 0.25, 0.90],
                [0.05, 0.65, 0.18],
                [0.95, 0.82, 0.05],
                [0.95, 0.45, 0.05],
                [0.08, 0.08, 0.08],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("prototypes", prototypes)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.max().detach() > 1:
            image = image / 255.0
        batch, _, height, width = image.shape
        device = image.device
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height, device=device),
            torch.linspace(0.0, 1.0, width, device=device),
            indexing="ij",
        )
        flat_image = image.permute(0, 2, 3, 1).reshape(batch, height * width, 3)
        flat_x = xx.reshape(1, height * width)
        flat_y = yy.reshape(1, height * width)
        features = []
        r = flat_image[:, :, 0]
        g = flat_image[:, :, 1]
        b = flat_image[:, :, 2]
        masks = [
            self._gate(r, 0.55, True) * self._gate(g, 0.35, False) * self._gate(b, 0.35, False),
            self._gate(b, 0.55, True) * self._gate(r, 0.35, False) * self._gate(g, 0.45, False),
            self._gate(g, 0.45, True) * self._gate(r, 0.35, False) * self._gate(b, 0.40, False),
            self._gate(r, 0.65, True) * self._gate(g, 0.55, True) * self._gate(b, 0.35, False),
            self._gate(r, 0.65, True) * self._gate(g, 0.25, True) * self._gate(g, 0.68, False) * self._gate(b, 0.35, False),
            self._gate(r, 0.20, False) * self._gate(g, 0.20, False) * self._gate(b, 0.20, False),
        ]
        for weights in masks:
            total = torch.sum(weights, dim=1).clamp_min(1e-6)
            cx = torch.sum(weights * flat_x, dim=1) / total
            cy = torch.sum(weights * flat_y, dim=1) / total
            confidence = total / float(height * width)
            features.extend([cx, cy, confidence])
        features = torch.stack(features, dim=1)
        return self.proj(features)

    @staticmethod
    def _gate(values: torch.Tensor, threshold: float, above: bool) -> torch.Tensor:
        scaled = (values - threshold) * 24.0
        if not above:
            scaled = -scaled
        return torch.sigmoid(scaled)


class VisionEncoder(nn.Module):
    def __init__(
        self,
        freeze: bool = True,
        output_dim: int = 512,
        pretrained: bool = True,
        use_torchvision: bool = True,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.uses_torchvision = False

        backbone = self._build_resnet(output_dim, pretrained, use_torchvision)
        if backbone is None:
            backbone = FallbackCNN(output_dim=output_dim)

        self.backbone = backbone
        if freeze and self.uses_torchvision:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def _build_resnet(
        self,
        output_dim: int,
        pretrained: bool,
        use_torchvision: bool,
    ) -> nn.Module | None:
        if not use_torchvision:
            return None

        try:
            from torchvision.models import ResNet18_Weights, resnet18

            weights = self._resolve_weights(ResNet18_Weights, pretrained)
            if pretrained and weights is None:
                return None
            resnet = resnet18(weights=weights)
            layers = list(resnet.children())[:-1]
            model = nn.Sequential(*layers, nn.Flatten(1))
            if output_dim != 512:
                model = nn.Sequential(model, nn.Linear(512, output_dim))
            self.uses_torchvision = True
            return model
        except Exception:
            return None

    def _resolve_weights(self, weights_enum: object, pretrained: bool) -> object | None:
        if not pretrained:
            return None
        weights = weights_enum.DEFAULT
        filename = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if checkpoint.exists():
            return weights
        return None

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 4:
            raise ValueError("image must have shape B C H W")
        if image.shape[1] != 3:
            raise ValueError("image must have three channels")

        image = image.float()
        if image.max().detach() > 1:
            image = image / 255.0

        if self.uses_torchvision:
            image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)

        return self.backbone(image)

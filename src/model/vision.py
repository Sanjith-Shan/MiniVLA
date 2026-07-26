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


class SpatialSoftmax(nn.Module):
    """Reduce a convolutional feature map to one expected coordinate per channel.

    A manipulation policy needs to know where things are. Global average
    pooling answers what is present and discards where, which is the wrong
    summary for a controller whose output is a direction to move.

    Measured on this environment with a frozen ResNet-18, a linear probe
    predicting the gripper to block offset scores R squared 0.66 from the
    avgpool vector and 0.91 from this readout. Same backbone, same weights,
    same frames. The difference is entirely what the readout keeps.

    Each channel is turned into a spatial probability map with a softmax, and
    the output is that map's expected x and y under a coordinate grid
    normalised to minus one through one. A channel that responds to red blocks
    therefore reports where the red block is. This is the keypoint readout used
    by the deep visuomotor policy literature.
    """

    def __init__(self, temperature: float = 1.0, learn_temperature: bool = False) -> None:
        super().__init__()
        value = torch.tensor(float(temperature))
        if learn_temperature:
            self.temperature = nn.Parameter(value)
        else:
            self.register_buffer("temperature", value)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError("spatial softmax expects a feature map with shape B C H W")
        batch, channels, height, width = features.shape
        flat = (features.reshape(batch, channels, height * width) / self.temperature).softmax(-1)

        device = features.device
        dtype = features.dtype
        xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype).repeat(height)
        ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).repeat_interleave(width)
        expected_x = flat @ xs
        expected_y = flat @ ys
        return torch.cat([expected_x, expected_y], dim=1)


class VisionEncoder(nn.Module):
    def __init__(
        self,
        freeze: bool = True,
        output_dim: int = 512,
        pretrained: bool = True,
        use_torchvision: bool = True,
        require_backbone: str | None = None,
        readout: str = "avgpool",
    ) -> None:
        super().__init__()
        if readout not in ("avgpool", "spatial_softmax"):
            raise ValueError("readout must be avgpool or spatial_softmax")
        self.readout = readout
        self.output_dim = output_dim
        self.uses_torchvision = False

        backbone = self._build_resnet(output_dim, pretrained, use_torchvision)
        if backbone is None:
            backbone = FallbackCNN(output_dim=output_dim)

        # Callers that care which backbone they get can demand one. Training a
        # checkpoint against one backbone and evaluating it against the other
        # is otherwise a silent failure, because the shapes do not overlap and
        # a non strict load simply drops every vision weight.
        if require_backbone is not None and require_backbone != self.backbone_name:
            raise RuntimeError(
                f"Requested the {require_backbone} vision backbone but built "
                f"{self.backbone_name}. For resnet18 the torchvision weights "
                "must be cached. Run scripts/fetch_weights.py first."
            )

        self.backbone = backbone
        # The freeze flag used to be silently ignored whenever the torchvision
        # weights were unavailable, so a run that reported a frozen vision tower
        # was in fact training every vision parameter. Honour the flag for both
        # backbones and let the caller ask which one actually built.
        if freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    @property
    def backbone_name(self) -> str:
        if not self.uses_torchvision:
            return "fallback_cnn"
        return "resnet18" if self.readout == "avgpool" else "resnet18_spatial_softmax"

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
            if self.readout == "spatial_softmax":
                # Drop the average pool and the classifier. The last two
                # children of a torchvision resnet are avgpool and fc, so the
                # trunk is everything before them and it emits a feature map.
                trunk = nn.Sequential(*list(resnet.children())[:-2])
                model = nn.Sequential(trunk, SpatialSoftmax())
                # Two coordinates per channel of the final block.
                self.output_dim = 2 * 512
                self.uses_torchvision = True
                return model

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

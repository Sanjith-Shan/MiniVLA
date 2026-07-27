from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from .action_head import ActionHead
from .fusion import MultimodalFusion
from .language import LanguageEncoder
from .vision import VisionEncoder


class MiniVLA(nn.Module):
    def __init__(
        self,
        freeze_vision: bool = True,
        vision_pretrained: bool = True,
        use_torchvision: bool = True,
        max_instruction_len: int = 12,
        require_backbone: str | None = None,
        readout: str = "avgpool",
    ) -> None:
        super().__init__()
        self.vision_encoder = VisionEncoder(
            freeze=freeze_vision,
            pretrained=vision_pretrained,
            use_torchvision=use_torchvision,
            require_backbone=require_backbone,
            readout=readout,
        )
        self.language_encoder = LanguageEncoder(max_len=max_instruction_len)
        self.fusion = MultimodalFusion(
            vision_dim=self.vision_encoder.output_dim,
            language_dim=self.language_encoder.output_dim,
        )
        self.action_head = ActionHead(input_dim=self.fusion.output_dim)

    def forward(
        self,
        image: torch.Tensor,
        instruction_tokens: torch.Tensor | str | Sequence[str],
    ) -> torch.Tensor:
        vision_features = self.vision_encoder(image)
        language_features = self.language_encoder(instruction_tokens)
        fused = self.fusion(vision_features, language_features)
        return self.action_head(fused)

    def forward_features(
        self,
        vision_features: torch.Tensor,
        instruction_tokens: torch.Tensor | str | Sequence[str],
    ) -> torch.Tensor:
        """Run everything downstream of the vision tower.

        The vision encoder is frozen in the default configuration, so its
        output for a given frame never changes during training. Recomputing a
        resnet forward for every sample of every epoch is the single largest
        cost in this pipeline and none of it produces a gradient. Precomputing
        the features once and training through this entry point instead is
        numerically identical and about two orders of magnitude faster.

        The parameters are shared with forward, so a model trained through here
        can be evaluated and exported through the normal image path with no
        conversion step.
        """
        language_features = self.language_encoder(instruction_tokens)
        fused = self.fusion(vision_features, language_features)
        return self.action_head(fused)

    def tokenize(self, instructions: str | Sequence[str]) -> torch.Tensor:
        if isinstance(instructions, str):
            return self.language_encoder.tokenize(instructions)
        return self.language_encoder.tokenize_batch(instructions)

    @property
    def backbone_name(self) -> str:
        return self.vision_encoder.backbone_name

    def count_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

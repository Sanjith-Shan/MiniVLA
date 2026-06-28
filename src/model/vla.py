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
    ) -> None:
        super().__init__()
        self.vision_encoder = VisionEncoder(
            freeze=freeze_vision,
            pretrained=vision_pretrained,
            use_torchvision=use_torchvision,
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

    def tokenize(self, instructions: str | Sequence[str]) -> torch.Tensor:
        if isinstance(instructions, str):
            return self.language_encoder.tokenize(instructions)
        return self.language_encoder.tokenize_batch(instructions)

    def count_trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

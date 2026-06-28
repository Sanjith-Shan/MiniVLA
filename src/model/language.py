from __future__ import annotations

import re
from collections.abc import Sequence

import torch
from torch import nn


DEFAULT_VOCAB = [
    "<pad>",
    "<unk>",
    "pick",
    "up",
    "the",
    "red",
    "blue",
    "green",
    "yellow",
    "orange",
    "block",
    "push",
    "to",
    "right",
    "stack",
    "on",
    "place",
    "left",
    "front",
    "back",
    "above",
    "onto",
    "and",
    "move",
    "grip",
    "open",
    "close",
]


class LanguageEncoder(nn.Module):
    def __init__(
        self,
        vocab: Sequence[str] | None = None,
        max_len: int = 12,
        embed_dim: int = 64,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        tokens = list(vocab) if vocab is not None else list(DEFAULT_VOCAB)
        if "<pad>" not in tokens:
            tokens.insert(0, "<pad>")
        if "<unk>" not in tokens:
            tokens.insert(1, "<unk>")

        self.vocab = {token: index for index, token in enumerate(tokens)}
        self.id_to_token = tokens
        self.pad_id = self.vocab["<pad>"]
        self.unk_id = self.vocab["<unk>"]
        self.max_len = max_len
        self.output_dim = output_dim

        self.embedding = nn.Embedding(len(tokens), embed_dim, padding_idx=self.pad_id)
        self.projection = nn.Linear(embed_dim, output_dim)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def words(self, instruction: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", instruction.lower())

    def tokenize(self, instruction: str) -> torch.Tensor:
        ids = [self.vocab.get(word, self.unk_id) for word in self.words(instruction)]
        ids = ids[: self.max_len]
        ids.extend([self.pad_id] * (self.max_len - len(ids)))
        return torch.tensor(ids, dtype=torch.long)

    def tokenize_batch(
        self,
        instructions: Sequence[str],
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        tokens = torch.stack([self.tokenize(instruction) for instruction in instructions], dim=0)
        if device is not None:
            tokens = tokens.to(device)
        return tokens

    def forward(self, tokens: torch.Tensor | str | Sequence[str]) -> torch.Tensor:
        if isinstance(tokens, str):
            tokens = self.tokenize_batch([tokens], device=self.embedding.weight.device)
        elif isinstance(tokens, Sequence) and not isinstance(tokens, torch.Tensor):
            tokens = self.tokenize_batch(tokens, device=self.embedding.weight.device)

        if tokens.ndim == 1:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape B T")

        tokens = tokens.to(device=self.embedding.weight.device, dtype=torch.long)
        embeddings = self.embedding(tokens)
        mask = (tokens != self.pad_id).unsqueeze(-1)
        lengths = mask.sum(dim=1).clamp_min(1)
        pooled = (embeddings * mask).sum(dim=1) / lengths
        return self.projection(pooled)

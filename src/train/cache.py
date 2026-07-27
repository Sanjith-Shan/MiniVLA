"""Precompute frozen vision features so training does not repeat them.

The default MiniVLA freezes the vision tower. Every epoch therefore pushes the
same frames through the same resnet and throws the result away, which produces
no gradient and dominates the wall clock. Caching turns a run that is bound by
the vision forward into one that is bound by a small MLP.

This is only valid while two conditions hold. The vision parameters must not
receive gradients, and the image seen by the encoder must be the same on every
epoch. The second condition rules out image augmentation, so the cache is opt
in and the caller is told plainly when it cannot be used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class CachedFeatures:
    features: torch.Tensor
    tokens: torch.Tensor
    actions: torch.Tensor

    def __len__(self) -> int:
        return int(self.features.shape[0])


class FeatureDataset(Dataset):
    """A dataset of precomputed vision features rather than images."""

    def __init__(self, cached: CachedFeatures) -> None:
        self.cached = cached
        # Kept so the trainer can still read action statistics and the vocab
        # off whatever it is handed.
        self.trajectories = None

    def __len__(self) -> int:
        return len(self.cached)

    def __getitem__(self, index: int):
        return (
            self.cached.features[index],
            self.cached.tokens[index],
            self.cached.actions[index],
        )


def vision_is_frozen(model) -> bool:
    encoder = getattr(model, "vision_encoder", None)
    if encoder is None:
        return False
    return not any(p.requires_grad for p in encoder.parameters())


def precompute_features(
    model,
    dataset,
    device: torch.device,
    batch_size: int = 64,
    verbose: bool = True,
) -> CachedFeatures:
    """Run the frozen vision tower once over a dataset.

    Raises when the tower is not frozen, because caching a tower that is still
    learning would silently freeze it partway through training.
    """
    if not vision_is_frozen(model):
        raise ValueError(
            "The vision tower has trainable parameters, so its features change "
            "during training and cannot be cached."
        )
    if getattr(dataset, "transform", None) is not None:
        raise ValueError(
            "This dataset applies an image transform, so the frame differs "
            "between epochs and the cache would be wrong. Disable the "
            "transform or train through the image path."
        )

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    encoder = model.vision_encoder.to(device).eval()

    features, tokens, actions = [], [], []
    with torch.no_grad():
        for image, token, action in loader:
            features.append(encoder(image.to(device)).cpu())
            tokens.append(token)
            actions.append(action)

    cached = CachedFeatures(
        features=torch.cat(features, dim=0),
        tokens=torch.cat(tokens, dim=0),
        actions=torch.cat(actions, dim=0),
    )
    if verbose:
        print(
            f"cached {len(cached)} vision features of width "
            f"{cached.features.shape[1]}"
        )
    return cached


def cached_datasets(model, train_dataset, val_dataset, device, batch_size: int = 64):
    """Build feature datasets for a train and validation pair."""
    train_cached = FeatureDataset(precompute_features(model, train_dataset, device, batch_size))
    val_cached = (
        FeatureDataset(precompute_features(model, val_dataset, device, batch_size))
        if val_dataset is not None
        else None
    )
    # The trainer reads the vocabulary off the training dataset, so carry it.
    train_cached.vocab = getattr(train_dataset, "vocab", None)
    if val_cached is not None:
        val_cached.vocab = getattr(val_dataset, "vocab", None)
    return train_cached, val_cached

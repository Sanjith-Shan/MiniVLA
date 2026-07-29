import json
import math
import random
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.train.config import TrainConfig
from src.train.losses import ActionStatistics, VLALoss, action_statistics, raw_action_mse


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None = None) -> torch.device:
    """Pick a device. cuda first, then Apple mps, then cpu.

    mps matters here because the resnet path upsamples every frame to 224 by
    224 and the cpu lane is several times slower for no reason on this machine.
    """
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _split_dataset(dataset: Any, config: TrainConfig):
    if isinstance(dataset, tuple) and len(dataset) == 2:
        train_dataset, val_dataset = dataset
        if val_dataset is not None:
            return train_dataset, val_dataset
        # Falling back to the training set as its own validation set makes early
        # stopping meaningless and silently reports a training number as a
        # validation number. Say so out loud rather than hiding it.
        warnings.warn(
            "No validation split was provided. Validation loss will be measured "
            "on the training data and early stopping is not meaningful.",
            RuntimeWarning,
            stacklevel=2,
        )
        return train_dataset, train_dataset
    split_fn = getattr(dataset, "split_by_trajectory", None)
    if callable(split_fn):
        return split_fn(val_fraction=config.val_fraction, seed=config.seed)
    val_size = max(1, int(len(dataset) * config.val_fraction))
    train_size = max(1, len(dataset) - val_size)
    generator = torch.Generator().manual_seed(config.seed)
    return random_split(dataset, [train_size, val_size], generator=generator)


def gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        norm = parameter.grad.detach().data.norm(2).item()
        total += norm * norm
    return math.sqrt(total)


def forward_batch(model: nn.Module, inputs: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Run the model on either raw images or precomputed vision features.

    A rank four batch is images and goes through the whole network. A rank two
    batch is cached features and skips the frozen vision tower, which is the
    same computation with the redundant part removed.
    """
    if inputs.ndim == 2:
        return model.forward_features(inputs, tokens)
    return model(inputs, tokens)


def _vocab_of(dataset: Any) -> dict[str, int] | None:
    vocab = getattr(dataset, "vocab", None)
    return dict(vocab) if isinstance(vocab, dict) else None


def _architecture_record(model: nn.Module) -> dict[str, Any]:
    """Record which backbone actually built, so a checkpoint can be loaded strictly.

    The vision encoder silently falls back to a hand written feature extractor
    when the torchvision weights are not cached. A checkpoint that does not say
    which one it was trained with can be loaded into the wrong architecture and
    evaluated as a partly random network without raising anything.
    """
    encoder = getattr(model, "vision_encoder", None)
    return {
        "vision_backbone": getattr(model, "backbone_name", "unknown"),
        "readout": getattr(encoder, "readout", "avgpool"),
        "vision_output_dim": int(getattr(encoder, "output_dim", 0)),
        "trainable_parameters": count_trainable_parameters(model),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }


def _evaluate(model, loader, loss_fn, device_obj) -> tuple[float, dict[str, float], dict[str, float]]:
    model.eval()
    total = 0.0
    count = 0
    parts_sum = {"delta": 0.0, "gripper": 0.0}
    raw_sum = {"dx": 0.0, "dy": 0.0, "dz": 0.0, "gripper": 0.0}
    with torch.no_grad():
        for image, tokens, action in loader:
            image = image.to(device_obj)
            tokens = tokens.to(device_obj)
            action = action.to(device_obj)
            pred = forward_batch(model, image, tokens)
            loss, parts = loss_fn(pred, action)
            batch_size = image.shape[0]
            total += float(loss) * batch_size
            count += batch_size
            for key, value in parts.items():
                parts_sum[key] += value * batch_size
            for key, value in raw_action_mse(pred, action).items():
                raw_sum[key] += value * batch_size

    divisor = max(1, count)
    return (
        total / divisor,
        {k: v / divisor for k, v in parts_sum.items()},
        {k: v / divisor for k, v in raw_sum.items()},
    )


def train_model(
    model: nn.Module,
    dataset: Any,
    config: TrainConfig,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    seed_everything(config.seed)
    device_obj = resolve_device(str(device) if device is not None else None)
    model.to(device_obj)

    train_dataset, val_dataset = _split_dataset(dataset, config)

    # The action scale is fitted on the training split only. Fitting it on the
    # full set would leak the validation target distribution into the loss.
    stats: ActionStatistics = action_statistics(train_dataset)
    loss_fn = VLALoss(stats.delta_std, gripper_weight=config.gripper_weight).to(device_obj)
    print(
        "action scale fitted on "
        f"{stats.sample_count} training transitions. "
        f"delta std {tuple(round(v, 5) for v in stats.delta_std)} "
        f"gripper mean {stats.gripper_mean:.3f}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("The model has no trainable parameters")
    optimizer = torch.optim.Adam(trainable, lr=config.lr)

    best_val = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"
    architecture = _architecture_record(model)
    vocab = _vocab_of(train_dataset)

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        grad_norms: list[float] = []
        # Without clipping the norm is only sampled once per epoch, because the
        # separate pass is the expensive part and an epoch mean is what the log
        # actually shows.
        epoch_needs_grad_norm = True
        train_parts = {"delta": 0.0, "gripper": 0.0}
        for image, tokens, action in train_loader:
            image = image.to(device_obj)
            tokens = tokens.to(device_obj)
            action = action.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            pred = forward_batch(model, image, tokens)
            loss, parts = loss_fn(pred, action)
            loss.backward()
            # clip_grad_norm_ returns the pre clipping total norm, so taking it
            # from there is the same number for free. Calling a separate
            # gradient_norm alongside it walked the parameter list a second time
            # and forced a device synchronisation per tensor, which on a small
            # cached feature model costs more than the training step itself.
            if config.grad_clip and config.grad_clip > 0:
                total_norm = torch.nn.utils.clip_grad_norm_(trainable, config.grad_clip)
                grad_norms.append(float(total_norm))
            elif epoch_needs_grad_norm:
                grad_norms.append(gradient_norm(model))
            optimizer.step()
            batch_size = image.shape[0]
            train_loss += float(loss.detach()) * batch_size
            train_count += batch_size
            for key, value in parts.items():
                train_parts[key] += value * batch_size
            epoch_needs_grad_norm = False

        mean_train = train_loss / max(1, train_count)
        mean_train_parts = {k: v / max(1, train_count) for k, v in train_parts.items()}
        mean_val, val_parts, val_raw = _evaluate(model, val_loader, loss_fn, device_obj)

        row = {
            "epoch": float(epoch),
            "train_loss": float(mean_train),
            "train_delta": float(mean_train_parts["delta"]),
            "train_gripper": float(mean_train_parts["gripper"]),
            "val_loss": float(mean_val),
            "val_delta": float(val_parts["delta"]),
            "val_gripper": float(val_parts["gripper"]),
            # Mean over the epoch rather than the value from the last batch.
            "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        }
        row.update({f"val_mse_{k}": float(v) for k, v in val_raw.items()})
        history.append(row)
        print(
            f"epoch {epoch:03d} train {mean_train:.4f} "
            f"(delta {mean_train_parts['delta']:.4f} grip {mean_train_parts['gripper']:.4f}) "
            f"val {mean_val:.4f} "
            f"(delta {val_parts['delta']:.4f} grip {val_parts['gripper']:.4f}) "
            f"grad {row['grad_norm']:.4f}"
        )

        if mean_val < best_val:
            best_val = mean_val
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "best_val_loss": best_val,
                    "epoch": epoch,
                    "action_statistics": stats.as_dict(),
                    "architecture": architecture,
                    "vocab": vocab,
                },
                best_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break

    history_path = checkpoint_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {
        "best_checkpoint": str(best_path),
        "best_val_loss": best_val,
        "best_epoch": best_epoch,
        "history": history,
        "action_statistics": stats.as_dict(),
        "architecture": architecture,
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

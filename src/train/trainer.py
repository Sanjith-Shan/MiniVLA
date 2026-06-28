import json
import math
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from src.train.config import TrainConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | None = None) -> torch.device:
    if device and device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _split_dataset(dataset: Any, config: TrainConfig):
    if isinstance(dataset, tuple) and len(dataset) == 2:
        train_dataset, val_dataset = dataset
        if val_dataset is not None:
            return train_dataset, val_dataset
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

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.lr,
    )
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    best_epoch = -1
    stale_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / "best.pt"

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        last_grad_norm = 0.0
        for image, tokens, action in train_loader:
            image = image.to(device_obj)
            tokens = tokens.to(device_obj)
            action = action.to(device_obj)
            optimizer.zero_grad(set_to_none=True)
            pred = model(image, tokens)
            loss = loss_fn(pred, action)
            loss.backward()
            last_grad_norm = gradient_norm(model)
            optimizer.step()
            batch_size = image.shape[0]
            train_loss += loss.item() * batch_size
            train_count += batch_size

        model.eval()
        val_loss = 0.0
        val_count = 0
        with torch.no_grad():
            for image, tokens, action in val_loader:
                image = image.to(device_obj)
                tokens = tokens.to(device_obj)
                action = action.to(device_obj)
                pred = model(image, tokens)
                loss = loss_fn(pred, action)
                batch_size = image.shape[0]
                val_loss += loss.item() * batch_size
                val_count += batch_size

        mean_train = train_loss / max(1, train_count)
        mean_val = val_loss / max(1, val_count)
        row = {
            "epoch": float(epoch),
            "train_loss": float(mean_train),
            "val_loss": float(mean_val),
            "grad_norm": float(last_grad_norm),
        }
        history.append(row)
        print(
            f"epoch {epoch:03d} train {mean_train:.6f} "
            f"val {mean_val:.6f} grad {last_grad_norm:.4f}"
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
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

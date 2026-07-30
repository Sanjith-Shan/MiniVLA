from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw


def _tokens(instruction: str, vocab: dict[str, int] | None = None) -> torch.Tensor:
    from src.data.dataset import tokenize_instruction

    ids = tokenize_instruction(instruction, vocab)
    return torch.as_tensor(ids, dtype=torch.long).unsqueeze(0)


def _overlay(frame: np.ndarray, text: str) -> np.ndarray:
    image = Image.fromarray(frame.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 18), fill=(255, 255, 255))
    draw.text((4, 3), text[:52], fill=(0, 0, 0))
    return np.asarray(image)


def record_rollout(
    model: Any,
    env: Any,
    task: Any = None,
    save_path: str = "videos/rollout.gif",
    max_steps: int = 50,
    device: str | None = None,
    vocab: dict[str, int] | None = None,
) -> bool:
    resolved = None if device in (None, "auto") else device
    device_obj = torch.device(resolved or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device_obj)
    model.eval()
    obs = env.reset(task=task)
    frames = [_overlay(obs["image"], obs["instruction"])]
    success = False
    with torch.no_grad():
        for _ in range(max_steps):
            image = torch.from_numpy(obs["image"]).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            tokens = _tokens(obs["instruction"], vocab)
            action = model(image.to(device_obj), tokens.to(device_obj)).cpu().numpy()[0]
            obs, _, done, info = env.step(action.astype(np.float32))
            frames.append(_overlay(obs["image"], obs["instruction"]))
            success = bool(info.get("success", False))
            if success or done:
                break

    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output, frames, duration=120, loop=0)
    return success

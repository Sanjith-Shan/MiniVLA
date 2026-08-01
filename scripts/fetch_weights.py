"""Download and cache the torchvision ResNet-18 weights.

The vision encoder falls back to a small hand written feature extractor when
these weights are not already in the torch hub cache, and it does so silently.
Every artifact in this repository was produced on that fallback path before
this script existed. Run it once so the advertised architecture is the one
that actually trains.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except Exception as exc:  # noqa: BLE001 a missing torchvision is a message, not a crash
        print(f"torchvision is not importable, so the weights cannot be fetched. {exc}")
        return 1

    weights = ResNet18_Weights.DEFAULT
    print(f"fetching {weights.url}")
    resnet18(weights=weights)

    from src.model.vision import VisionEncoder

    encoder = VisionEncoder(freeze=True)
    print(f"vision backbone now builds as {encoder.backbone_name}.")
    return 0 if encoder.backbone_name == "resnet18" else 1


if __name__ == "__main__":
    raise SystemExit(main())

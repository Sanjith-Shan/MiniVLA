import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model import LanguageEncoder, MiniVLA


def make_model() -> MiniVLA:
    return MiniVLA(vision_pretrained=False, use_torchvision=False)


def test_forward_output_shape() -> None:
    model = make_model()
    images = torch.rand(3, 3, 128, 128)
    tokens = model.tokenize(["pick up the red block", "push the blue block to the right", "stack the green block on the yellow block"])

    actions = model(images, tokens)

    assert actions.shape == (3, 4)


def test_action_bounds() -> None:
    model = make_model()
    images = torch.rand(4, 3, 128, 128)
    tokens = model.tokenize(["pick up the red block"] * 4)

    actions = model(images, tokens)

    assert torch.all(actions[:, :3] >= -0.05)
    assert torch.all(actions[:, :3] <= 0.05)
    assert torch.all(actions[:, 3] >= 0.0)
    assert torch.all(actions[:, 3] <= 1.0)


def test_model_is_deterministic_with_same_seed() -> None:
    images = torch.rand(2, 3, 128, 128)
    instructions = ["pick up the red block", "push the orange block to the right"]

    torch.manual_seed(123)
    first = make_model()
    first.eval()
    first_tokens = first.tokenize(instructions)
    first_actions = first(images, first_tokens)

    torch.manual_seed(123)
    second = make_model()
    second.eval()
    second_tokens = second.tokenize(instructions)
    second_actions = second(images, second_tokens)

    assert torch.allclose(first_actions, second_actions)
    assert torch.allclose(first_actions, first(images, first_tokens))


def test_tokenization_is_simple_and_padded() -> None:
    encoder = LanguageEncoder(max_len=8)

    tokens = encoder.tokenize("Pick up the red block!")
    words = [encoder.id_to_token[token_id] for token_id in tokens.tolist()]

    assert words[:5] == ["pick", "up", "the", "red", "block"]
    assert tokens.shape == (8,)
    assert tokens[-1].item() == encoder.pad_id


def test_unknown_tokens_map_to_unknown_id() -> None:
    encoder = LanguageEncoder(max_len=4)

    tokens = encoder.tokenize("rotate cyan block")

    assert tokens[0].item() == encoder.unk_id
    assert tokens[1].item() == encoder.unk_id
    assert tokens[2].item() == encoder.vocab["block"]


def test_trainable_parameter_count_under_one_million() -> None:
    model = make_model()

    assert model.count_trainable_parameters() < 1_000_000

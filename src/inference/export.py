"""ONNX export for the MiniVLA policy.

The exported graph is one self contained file holding the vision tower, the
language encoder, the fusion trunk, and the action head, with a dynamic batch
axis on both inputs and on the output.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.inference.policy import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    NormalizedVLA,
    load_minivla,
    sample_batch,
)

DEFAULT_ONNX_PATH = Path("checkpoints/minivla.onnx")
DEFAULT_OPSET = 17


def export_onnx(
    checkpoint_path: str | Path | None = "checkpoints/best.pt",
    output_path: str | Path = DEFAULT_ONNX_PATH,
    opset: int = DEFAULT_OPSET,
    example_batch: int = 1,
) -> dict[str, Any]:
    """Write the full policy to a single ONNX file with a dynamic batch axis."""

    model, meta = load_minivla(checkpoint_path, device="cpu")
    wrapper = NormalizedVLA(model).eval()

    images, tokens = sample_batch(example_batch, seed=7)
    image_tensor = torch.from_numpy(images)
    token_tensor = torch.from_numpy(tokens)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    dynamic_axes = {
        INPUT_NAMES[0]: {0: "batch"},
        INPUT_NAMES[1]: {0: "batch"},
        OUTPUT_NAMES[0]: {0: "batch"},
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (image_tensor, token_tensor),
                str(output),
                export_params=True,
                opset_version=opset,
                do_constant_folding=True,
                input_names=list(INPUT_NAMES),
                output_names=list(OUTPUT_NAMES),
                dynamic_axes=dynamic_axes,
                dynamo=False,
            )

    record = dict(meta)
    record.update(
        {
            "onnx_path": str(output),
            "opset": opset,
            "size_bytes": output.stat().st_size,
            "input_names": list(INPUT_NAMES),
            "output_names": list(OUTPUT_NAMES),
            "dynamic_axis": "batch",
        }
    )
    return record


def check_onnx_graph(onnx_path: str | Path) -> dict[str, Any]:
    """Structural check that the graph is self contained and batch dynamic."""

    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    def describe(values) -> list[dict[str, Any]]:
        described = []
        for value in values:
            dims = []
            for dim in value.type.tensor_type.shape.dim:
                dims.append(dim.dim_param if dim.dim_param else int(dim.dim_value))
            described.append({"name": value.name, "shape": dims})
        return described

    initializers = {item.name for item in model.graph.initializer}
    external_inputs = [item for item in model.graph.input if item.name not in initializers]
    return {
        "inputs": describe(external_inputs),
        "outputs": describe(model.graph.output),
        "node_count": len(model.graph.node),
        "initializer_count": len(model.graph.initializer),
        "ir_version": model.ir_version,
        "opset": [{"domain": entry.domain, "version": entry.version} for entry in model.opset_import],
    }


def verify_onnx_export(
    onnx_path: str | Path,
    checkpoint_path: str | Path | None = "checkpoints/best.pt",
    batch_sizes: tuple[int, ...] = (1, 4, 16),
    tolerance: float = 1e-4,
) -> dict[str, Any]:
    """Compare the exported graph against eager PyTorch on this machine."""

    import onnxruntime

    model, _ = load_minivla(checkpoint_path, device="cpu")
    wrapper = NormalizedVLA(model).eval()

    session = onnxruntime.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    results = []
    worst = 0.0
    for batch_size in batch_sizes:
        images, tokens = sample_batch(batch_size, seed=11 + batch_size)
        with torch.no_grad():
            reference = wrapper(torch.from_numpy(images), torch.from_numpy(tokens)).numpy()
        produced = session.run(
            list(OUTPUT_NAMES),
            {INPUT_NAMES[0]: images, INPUT_NAMES[1]: tokens},
        )[0]
        difference = float(np.abs(reference - produced).max())
        worst = max(worst, difference)
        results.append(
            {
                "batch_size": batch_size,
                "max_abs_diff": difference,
                "shape": list(produced.shape),
                "within_tolerance": difference <= tolerance,
            }
        )

    return {
        "tolerance": tolerance,
        "max_abs_diff": worst,
        "passed": worst <= tolerance,
        "per_batch": results,
    }

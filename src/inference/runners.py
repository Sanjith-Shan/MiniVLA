"""One calling convention for every inference backend.

Each runner exposes the same batched infer call and the same single observation
control loop call, so a latency number from one lane means the same thing as a
latency number from another.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.inference.availability import hardware_label
from src.inference.policy import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    NormalizedVLA,
    postprocess_action,
    preprocess_image,
    preprocess_instruction,
)


class BaseRunner:
    runtime = "unknown"
    precision = "fp32"
    device = "cpu"

    def __init__(self) -> None:
        self.size_bytes = 0

    @property
    def label(self) -> str:
        return f"{self.runtime} {self.device} {self.precision}"

    @property
    def hardware(self) -> str:
        return hardware_label(self.device)

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_action(self, image: np.ndarray, instruction: str) -> np.ndarray:
        """The full observation to action path that the benchmark times."""

        image_batch = preprocess_image(image)
        token_batch = preprocess_instruction(instruction)
        raw = self.infer(image_batch, token_batch)
        return postprocess_action(raw[0])

    def synchronize(self) -> None:
        return None

    def close(self) -> None:
        return None


class TorchRunner(BaseRunner):
    runtime = "pytorch"

    def __init__(self, model, device: str = "cpu", precision: str = "fp32", size_bytes: int = 0) -> None:
        super().__init__()
        import torch

        self._torch = torch
        self.device = device
        self.precision = precision
        self.module = NormalizedVLA(model).eval().to(device)
        if precision == "fp16":
            if device != "cuda":
                raise ValueError("fp16 eager is only measured on cuda")
            self.module = self.module.half()
        self.size_bytes = size_bytes
        self._dtype = torch.float16 if precision == "fp16" else torch.float32

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        torch = self._torch
        image_tensor = torch.from_numpy(np.ascontiguousarray(images)).to(
            device=self.device, dtype=self._dtype
        )
        token_tensor = torch.from_numpy(np.ascontiguousarray(tokens)).to(
            device=self.device, dtype=torch.long
        )
        with torch.inference_mode():
            output = self.module(image_tensor, token_tensor)
        return output.float().cpu().numpy()

    def synchronize(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.synchronize()


class OnnxRuntimeRunner(BaseRunner):
    runtime = "onnxruntime"

    def __init__(self, onnx_path: str | Path, provider: str = "CPUExecutionProvider") -> None:
        super().__init__()
        import onnxruntime

        self.provider = provider
        self.device = "cuda" if provider == "CUDAExecutionProvider" else "cpu"
        self.precision = "fp32"
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = onnxruntime.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=[provider],
        )
        self.size_bytes = Path(onnx_path).stat().st_size

    @property
    def label(self) -> str:
        return f"onnxruntime {self.provider.replace('ExecutionProvider', '')} {self.precision}"

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        feeds = {
            INPUT_NAMES[0]: np.ascontiguousarray(images, dtype=np.float32),
            INPUT_NAMES[1]: np.ascontiguousarray(tokens, dtype=np.int64),
        }
        return self.session.run(list(OUTPUT_NAMES), feeds)[0]

    def synchronize(self) -> None:
        if self.device != "cuda":
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


class OpenVINORunner(BaseRunner):
    runtime = "openvino"
    device = "cpu"
    precision = "fp32"

    def __init__(self, onnx_path: str | Path, device_name: str = "CPU") -> None:
        super().__init__()
        import openvino as ov

        core = ov.Core()
        model = core.read_model(str(onnx_path))
        # openvino picks a reduced inference precision by default on some cpus,
        # so pin f32 to keep this lane comparable with the other fp32 lanes
        self.compiled = core.compile_model(model, device_name, {"INFERENCE_PRECISION_HINT": "f32"})
        self.request = self.compiled.create_infer_request()
        self.size_bytes = Path(onnx_path).stat().st_size
        self.device_name = device_name
        self.compiled_precision = str(self.compiled.get_property("INFERENCE_PRECISION_HINT"))

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        inputs = [
            np.ascontiguousarray(images, dtype=np.float32),
            np.ascontiguousarray(tokens, dtype=np.int64),
        ]
        result = self.request.infer(inputs)
        return np.asarray(next(iter(result.values())))


class TrtRunner(BaseRunner):
    runtime = "tensorrt"
    device = "cuda"

    def __init__(self, engine_path: str | Path, precision: str = "fp32") -> None:
        super().__init__()
        from src.inference.trt_engine import TensorRTRunner

        self.precision = precision
        self.engine = TensorRTRunner(engine_path)
        self.size_bytes = self.engine.size_bytes

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        return self.engine.infer(images, tokens)

    def synchronize(self) -> None:
        self.engine.synchronize()


class RunnerPolicy:
    """Adapts a runner to the interface the existing rollout harness expects.

    src.eval.rollout.evaluate calls to, eval, and then the module itself with an
    image tensor and a token tensor, so the quantized lanes can be scored by the
    same harness that scores eager PyTorch.
    """

    def __init__(self, runner: BaseRunner) -> None:
        self.runner = runner

    def to(self, *args, **kwargs) -> "RunnerPolicy":
        return self

    def eval(self) -> "RunnerPolicy":
        return self

    def train(self, mode: bool = True) -> "RunnerPolicy":
        return self

    def __call__(self, image, tokens):
        import torch

        images = np.ascontiguousarray(image.detach().cpu().numpy(), dtype=np.float32)
        token_array = np.ascontiguousarray(tokens.detach().cpu().numpy(), dtype=np.int64)
        output = self.runner.infer(images, token_array)
        return torch.from_numpy(np.asarray(output, dtype=np.float32))

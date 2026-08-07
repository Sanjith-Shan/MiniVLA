"""Minimal, self contained inference benchmark for MiniVLA on an NVIDIA GPU.

Deliberately small. It builds nothing, it depends on nothing in this repository
beyond the model definition, and every backend it cannot construct is reported
as a row saying why rather than aborting the sweep.

What it reports, per backend and batch size.
  latency p50 and p99 in milliseconds, measured with cuda events
  throughput in inferences per second
  action error against PyTorch fp32 on identical inputs
  peak device memory and engine size on disk
  NVML power draw during the run where the binding is present

The single number that matters for a robot is the batch one end to end action
latency, because that is the control loop period. Batched throughput is
reported too, since it is what a data centre cares about, but the two are not
interchangeable and are kept in separate tables.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

NOT_AVAILABLE = "not available"


def hardware_record() -> dict:
    record = {"collected_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        record["gpu_name"] = torch.cuda.get_device_name(0)
        major, minor = torch.cuda.get_device_capability(0)
        record["compute_capability"] = f"{major}.{minor}"
        record["total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as exc:  # noqa: BLE001 a missing gpu is a row, not a crash
        record["gpu_name"] = f"{NOT_AVAILABLE} ({exc})"
    record["torch"] = torch.__version__
    record["cuda_build"] = torch.version.cuda
    try:
        import tensorrt as trt

        record["tensorrt"] = trt.__version__
    except Exception:  # noqa: BLE001
        record["tensorrt"] = NOT_AVAILABLE
    try:
        import subprocess

        record["driver_version"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        record["driver_version"] = NOT_AVAILABLE
    return record


def power_watts() -> float | None:
    try:
        import pynvml as nvml
    except Exception:  # noqa: BLE001
        try:
            import nvidia_ml_py as nvml  # type: ignore
        except Exception:  # noqa: BLE001
            return None
    try:
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        return nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    except Exception:  # noqa: BLE001
        return None


class TorchRunner:
    def __init__(self, model, half: bool = False):
        self.model = model.cuda().eval()
        self.half = half

    def __call__(self, image, tokens):
        with torch.no_grad():
            if self.half:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = self.model(image, tokens)
            else:
                out = self.model(image, tokens)
        return out.float()


class TRTRunner:
    """Minimal TensorRT 10 execution wrapper backed by torch device buffers."""

    def __init__(self, engine_path: str):
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as handle:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(handle.read())
        if self.engine is None:
            raise RuntimeError("the engine failed to deserialize")
        self.context = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names
                       if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names
                        if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        self.stream = torch.cuda.Stream()
        self.size_bytes = os.path.getsize(engine_path)

    def _torch_dtype(self, name):
        mapping = {
            self.trt.DataType.FLOAT: torch.float32,
            self.trt.DataType.HALF: torch.float16,
            self.trt.DataType.INT32: torch.int32,
            self.trt.DataType.INT64: torch.int64,
            self.trt.DataType.INT8: torch.int8,
            self.trt.DataType.BOOL: torch.bool,
        }
        return mapping[self.engine.get_tensor_dtype(name)]

    def __call__(self, image, tokens):
        feed = {"image": image, "instruction_tokens": tokens}
        buffers = {}
        for name in self.inputs:
            tensor = feed[name].to(self._torch_dtype(name)).contiguous().cuda()
            self.context.set_input_shape(name, tuple(tensor.shape))
            buffers[name] = tensor
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
        for name in self.outputs:
            shape = tuple(self.context.get_tensor_shape(name))
            tensor = torch.empty(shape, dtype=self._torch_dtype(name), device="cuda")
            buffers[name] = tensor
            self.context.set_tensor_address(name, int(tensor.data_ptr()))
        with torch.cuda.stream(self.stream):
            ok = self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        if not ok:
            raise RuntimeError("execute_async_v3 returned false")
        return buffers[self.outputs[0]].float()


class ORTRunner:
    def __init__(self, onnx_path: str, providers):
        import onnxruntime as ort

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.provider = self.session.get_providers()[0]

    def __call__(self, image, tokens):
        out = self.session.run(
            ["action"],
            {"image": image.cpu().numpy().astype(np.float32),
             "instruction_tokens": tokens.cpu().numpy().astype(np.int64)},
        )[0]
        return torch.from_numpy(out).float()


def timed(runner, image, tokens, iterations: int, warmup: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        runner(image, tokens)
    torch.cuda.synchronize()
    samples = []
    start_all = time.perf_counter()
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        runner(image, tokens)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    wall = time.perf_counter() - start_all
    samples.sort()
    p50 = statistics.median(samples)
    p99 = samples[min(len(samples) - 1, int(round(0.99 * (len(samples) - 1))))]
    throughput = iterations * image.shape[0] / wall
    return p50, p99, throughput


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_resnet18.pt")
    parser.add_argument("--onnx", default="checkpoints/minivla_rn18.onnx")
    parser.add_argument("--engine-dir", default="checkpoints/trt")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--output", default="results/a100")
    args = parser.parse_args()

    from src.model.vla import MiniVLA

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("architecture", {})
    model = MiniVLA(
        freeze_vision=True,
        require_backbone=architecture.get("vision_backbone"),
        readout=architecture.get("readout", "avgpool"),
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    def cotenants() -> list[str]:
        try:
            import subprocess

            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip()
            return [line for line in out.splitlines() if line]
        except Exception:  # noqa: BLE001
            return []

    hardware = hardware_record()
    hardware["cotenant_processes_at_start"] = cotenants()
    print(json.dumps(hardware, indent=2))

    backends: dict[str, object] = {}
    notes: dict[str, str] = {}

    backends["pytorch_fp32"] = TorchRunner(model, half=False)
    backends["pytorch_fp16_autocast"] = TorchRunner(model, half=True)

    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        wanted = ["CUDAExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        runner = ORTRunner(args.onnx, wanted)
        if runner.provider == "CUDAExecutionProvider":
            backends["onnxruntime_cuda"] = runner
        else:
            # It loaded, but on the cpu. Keep it as a labelled reference lane and
            # say plainly that it is not a gpu number.
            backends["onnxruntime_cpu_fallback"] = runner
            notes["onnxruntime_cuda"] = (
                "the CUDAExecutionProvider failed to load on this image, it needs "
                "CUDA 13 and libcublasLt.so.13 while the driver here is CUDA 12.8. "
                f"the session fell back to {runner.provider}, so that row is a CPU "
                "number and is not comparable to the GPU rows"
            )
    except Exception as exc:  # noqa: BLE001
        notes["onnxruntime_cuda"] = f"onnxruntime unavailable, {exc}"

    for precision in ("fp32", "fp16", "int8"):
        path = Path(args.engine_dir) / f"minivla_{precision}.engine"
        key = f"tensorrt_{precision}"
        if not path.exists():
            notes[key] = f"no engine at {path}"
            continue
        try:
            backends[key] = TRTRunner(str(path))
        except Exception as exc:  # noqa: BLE001
            notes[key] = f"engine failed to load, {type(exc).__name__} {exc}"

    print("\nbackends ready:", ", ".join(backends))
    for key, why in notes.items():
        print(f"  {key} is {NOT_AVAILABLE}. {why}")

    generator = torch.Generator().manual_seed(0)
    rows = []
    for batch in args.batch_sizes:
        image = torch.rand(batch, 3, 128, 128, generator=generator).cuda()
        tokens = torch.randint(0, 14, (batch, 12), generator=generator).cuda()

        with torch.no_grad():
            reference = backends["pytorch_fp32"](image, tokens).cpu()

        for name, runner in backends.items():
            if name.endswith("cpu_fallback") and batch != min(args.batch_sizes):
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                out = runner(image, tokens).cpu()
                max_abs = float((out - reference).abs().max())
                mean_abs = float((out - reference).abs().mean())
                slow = name.endswith("cpu_fallback")
                iterations = 10 if slow else args.iterations
                warmup = 2 if slow else args.warmup
                p50, p99, throughput = timed(runner, image, tokens, iterations, warmup)
                rows.append({
                    "backend": name, "batch_size": batch,
                    "p50_ms": p50, "p99_ms": p99, "throughput_per_s": throughput,
                    "max_abs_action_error": max_abs, "mean_abs_action_error": mean_abs,
                    "peak_device_mem_bytes": int(torch.cuda.max_memory_allocated()),
                    "engine_bytes": getattr(runner, "size_bytes", None),
                    "power_w": power_watts(),
                })
                print(f"  batch {batch:3d}  {name:24s} p50 {p50:8.3f} ms  p99 {p99:8.3f} ms  "
                      f"{throughput:10.1f} inf/s  max err {max_abs:.3e}")
            except Exception as exc:  # noqa: BLE001 a failing backend is a row, not a crash
                notes[f"{name}@{batch}"] = f"{type(exc).__name__} {exc}"
                print(f"  batch {batch:3d}  {name:24s} FAILED {type(exc).__name__} {exc}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    hardware["cotenant_processes_at_end"] = cotenants()
    (out_dir / "benchmark.json").write_text(
        json.dumps({"hardware": hardware, "rows": rows, "unavailable": notes}, indent=2),
        encoding="utf-8",
    )
    print(f"\nwrote {out_dir / 'benchmark.json'} with {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

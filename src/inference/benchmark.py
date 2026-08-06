"""Measurement engine for the MiniVLA inference sweep.

The headline number here is end to end action latency at batch size one, the
observation to action path a control loop actually pays for. Batched encoder
throughput is measured separately and labeled as the offline number.
"""

from __future__ import annotations

import platform
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.inference import availability
from src.inference.policy import (
    postprocess_action,
    preprocess_image,
    preprocess_instruction,
)
from src.inference.power import NOT_AVAILABLE, GpuSampler
from src.inference.runners import (
    BaseRunner,
    OnnxRuntimeRunner,
    OpenVINORunner,
    RunnerPolicy,
    TorchRunner,
    TrtRunner,
)
from src.inference.trt_engine import DEFAULT_ENGINE_DIR, PRECISIONS, engine_path_for

DEFAULT_BATCH_SIZES = (1, 8, 32)


@dataclass
class LaneSpec:
    key: str
    runtime: str
    device: str
    precision: str
    display: str
    build: Callable[[], BaseRunner] | None = None
    skip_reason: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.build is not None and not self.skip_reason

    @property
    def hardware(self) -> str:
        return availability.hardware_label(self.device)


def peak_process_memory_mb() -> float:
    """Peak resident memory of this process, in megabytes."""

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024.0 * 1024.0 if platform.system() == "Darwin" else 1024.0
    return float(usage) / divisor


def _torch_peak_allocated_mb() -> Any:
    try:
        import torch

        if not torch.cuda.is_available():
            return NOT_AVAILABLE
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    except Exception:
        return NOT_AVAILABLE


def _reset_torch_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def plan_lanes(
    onnx_path: str | Path,
    checkpoint_path: str | Path | None,
    engine_dir: str | Path = DEFAULT_ENGINE_DIR,
    model_loader: Callable[[], Any] | None = None,
) -> list[LaneSpec]:
    """Describe every runtime and precision cell, available or not."""

    onnx_file = Path(onnx_path)
    checkpoint_size = Path(checkpoint_path).stat().st_size if checkpoint_path and Path(checkpoint_path).exists() else 0
    statuses = availability.describe_runtimes()
    onnx_missing = "" if onnx_file.exists() else f"the onnx file {onnx_file} does not exist yet"
    model_missing = "" if model_loader is not None else "no eager model loader was supplied"

    lanes: list[LaneSpec] = []

    lanes.append(
        LaneSpec(
            key="pytorch_cpu_fp32",
            runtime="PyTorch eager",
            device="cpu",
            precision="fp32",
            display="PyTorch eager CPU",
            build=(lambda: TorchRunner(model_loader(), "cpu", "fp32", checkpoint_size))
            if model_loader
            else None,
            skip_reason=model_missing,
        )
    )

    cuda_status = statuses["torch_cuda"]
    for precision in ("fp32", "fp16"):
        lanes.append(
            LaneSpec(
                key=f"pytorch_cuda_{precision}",
                runtime="PyTorch eager",
                device="cuda",
                precision=precision,
                display="PyTorch eager CUDA",
                build=(
                    lambda precision=precision: TorchRunner(
                        model_loader(), "cuda", precision, checkpoint_size
                    )
                )
                if (cuda_status.available and model_loader)
                else None,
                skip_reason=cuda_status.reason or model_missing,
            )
        )

    ort_status = statuses["onnxruntime_cpu"]
    lanes.append(
        LaneSpec(
            key="onnxruntime_cpu_fp32",
            runtime="ONNX Runtime",
            device="cpu",
            precision="fp32",
            display="ONNX Runtime CPU EP",
            build=(lambda: OnnxRuntimeRunner(onnx_file, "CPUExecutionProvider"))
            if (ort_status.available and not onnx_missing)
            else None,
            skip_reason=ort_status.reason or onnx_missing,
        )
    )

    ort_cuda_status = statuses["onnxruntime_cuda"]
    lanes.append(
        LaneSpec(
            key="onnxruntime_cuda_fp32",
            runtime="ONNX Runtime",
            device="cuda",
            precision="fp32",
            display="ONNX Runtime CUDA EP",
            build=(lambda: OnnxRuntimeRunner(onnx_file, "CUDAExecutionProvider"))
            if (ort_cuda_status.available and not onnx_missing)
            else None,
            skip_reason=ort_cuda_status.reason or onnx_missing,
        )
    )

    openvino_status = statuses["openvino_cpu"]
    lanes.append(
        LaneSpec(
            key="openvino_cpu_fp32",
            runtime="OpenVINO",
            device="cpu",
            precision="fp32",
            display="OpenVINO CPU",
            build=(lambda: OpenVINORunner(onnx_file, "CPU"))
            if (openvino_status.available and not onnx_missing)
            else None,
            skip_reason=openvino_status.reason or onnx_missing,
        )
    )

    trt_status = statuses["tensorrt"]
    for precision in PRECISIONS:
        engine_file = engine_path_for(precision, engine_dir)
        reason = trt_status.reason
        if not reason and not engine_file.exists():
            reason = f"no engine at {engine_file}, run scripts/build_trt_engines.py on a CUDA machine"
        lanes.append(
            LaneSpec(
                key=f"tensorrt_{precision}",
                runtime="TensorRT",
                device="cuda",
                precision=precision,
                display="TensorRT CUDA",
                build=(lambda engine_file=engine_file, precision=precision: TrtRunner(engine_file, precision))
                if not reason
                else None,
                skip_reason=reason,
                extras={"engine_path": str(engine_file)},
            )
        )

    return lanes


def measure_control_loop(
    runner: BaseRunner,
    frames: Sequence[np.ndarray],
    instructions: Sequence[str],
    warmup: int = 20,
    iterations: int = 200,
) -> dict[str, Any]:
    """Time the full observation to action path at batch size one."""

    count = len(frames)
    for index in range(warmup):
        runner.predict_action(frames[index % count], instructions[index % count])
    runner.synchronize()

    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        frame = frames[index % count]
        instruction = instructions[index % count]
        started = time.perf_counter()
        runner.predict_action(frame, instruction)
        runner.synchronize()
        samples[index] = (time.perf_counter() - started) * 1000.0

    p50 = float(np.percentile(samples, 50))
    return {
        "iterations": iterations,
        "warmup": warmup,
        "p50_ms": p50,
        "p90_ms": float(np.percentile(samples, 90)),
        "p99_ms": float(np.percentile(samples, 99)),
        "mean_ms": float(samples.mean()),
        "min_ms": float(samples.min()),
        "max_ms": float(samples.max()),
        "control_rate_hz": 1000.0 / p50 if p50 > 0 else float("inf"),
        "worst_case_rate_hz": 1000.0 / float(np.percentile(samples, 99)),
    }


def measure_stage_breakdown(
    runner: BaseRunner,
    frames: Sequence[np.ndarray],
    instructions: Sequence[str],
    iterations: int = 100,
) -> dict[str, float]:
    """Split the control loop into preprocessing, model, and postprocessing."""

    count = len(frames)
    preprocess = np.empty(iterations)
    model = np.empty(iterations)
    postprocess = np.empty(iterations)

    for index in range(iterations):
        frame = frames[index % count]
        instruction = instructions[index % count]

        started = time.perf_counter()
        image_batch = preprocess_image(frame)
        token_batch = preprocess_instruction(instruction)
        middle = time.perf_counter()
        raw = runner.infer(image_batch, token_batch)
        runner.synchronize()
        after_model = time.perf_counter()
        postprocess_action(raw[0])
        finished = time.perf_counter()

        preprocess[index] = (middle - started) * 1000.0
        model[index] = (after_model - middle) * 1000.0
        postprocess[index] = (finished - after_model) * 1000.0

    return {
        "preprocess_ms_p50": float(np.percentile(preprocess, 50)),
        "model_ms_p50": float(np.percentile(model, 50)),
        "postprocess_ms_p50": float(np.percentile(postprocess, 50)),
    }


def measure_batch_throughput(
    runner: BaseRunner,
    images: np.ndarray,
    tokens: np.ndarray,
    batch_size: int,
    warmup: int = 5,
    iterations: int = 30,
) -> dict[str, Any]:
    """Offline batched throughput, reported separately from control latency."""

    pool = images.shape[0]
    repeats = int(np.ceil(batch_size / pool))
    image_batch = np.ascontiguousarray(np.tile(images, (repeats, 1, 1, 1))[:batch_size])
    token_batch = np.ascontiguousarray(np.tile(tokens, (repeats, 1))[:batch_size])

    for _ in range(warmup):
        runner.infer(image_batch, token_batch)
    runner.synchronize()

    samples = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        started = time.perf_counter()
        runner.infer(image_batch, token_batch)
        runner.synchronize()
        samples[index] = (time.perf_counter() - started) * 1000.0

    p50 = float(np.percentile(samples, 50))
    return {
        "batch_size": batch_size,
        "iterations": iterations,
        "batch_latency_p50_ms": p50,
        "batch_latency_p99_ms": float(np.percentile(samples, 99)),
        "samples_per_second": (batch_size * 1000.0 / p50) if p50 > 0 else float("inf"),
    }


def predict_actions(
    runner: BaseRunner,
    images: np.ndarray,
    tokens: np.ndarray,
    chunk: int = 32,
) -> np.ndarray:
    outputs = []
    for start in range(0, images.shape[0], chunk):
        stop = start + chunk
        outputs.append(np.asarray(runner.infer(images[start:stop], tokens[start:stop]), dtype=np.float32))
    return np.concatenate(outputs, axis=0)


def action_difference(actions: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
    difference = np.abs(actions - reference)
    return {
        "mean_abs_diff": float(difference.mean()),
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff_delta_xyz": float(difference[:, :3].mean()),
        "mean_abs_diff_gripper": float(difference[:, 3].mean()),
        "samples": int(actions.shape[0]),
    }


def rollout_success(
    runner: BaseRunner,
    episodes: int,
    max_steps: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Task success rate from the existing evaluation harness."""

    from src.env.tabletop import TabletopEnv
    from src.eval.rollout import evaluate

    env = TabletopEnv(render=False, seed=seed)
    try:
        summary = evaluate(
            RunnerPolicy(runner),
            env,
            num_episodes=episodes,
            max_steps=max_steps,
            device="cpu",
        )
    finally:
        env.close()

    rows = summary["rows"]
    overall = next((row for row in rows if row["task"] == "Overall"), None)
    return {
        "episodes": episodes,
        "max_steps": max_steps,
        "seed": seed,
        "overall_success_rate": float(overall["success_rate"]) if overall else 0.0,
        "rows": rows,
    }


REFERENCE_LANE = "pytorch_cpu_fp32"


def _load_engine_report(engine_dir: str | Path) -> dict[str, Any]:
    import json

    path = Path(engine_dir) / "build_report.json"
    if not path.exists():
        status = availability.tensorrt_status()
        return {
            "builds": [],
            "reason": status.reason or "no engine build report was found",
        }
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as error:
        return {"builds": [], "reason": f"the engine build report could not be read. {error}"}


def _measure_lane(
    lane: LaneSpec,
    frames: list[np.ndarray],
    instructions: list[str],
    images: np.ndarray,
    tokens: np.ndarray,
    batch_sizes: Sequence[int],
    latency_iterations: int,
    latency_warmup: int,
    throughput_iterations: int,
    stage_iterations: int,
    rollout_episodes: int,
    rollout_max_steps: int,
    reference_actions: np.ndarray | None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "key": lane.key,
        "runtime": lane.runtime,
        "device": lane.device,
        "precision": lane.precision,
        "display": lane.display,
        "hardware": lane.hardware,
        "status": "skipped",
        "skip_reason": lane.skip_reason,
        "control_loop": None,
        "stages": None,
        "throughput": {},
        "accuracy": None,
        "rollout": None,
        "power": None,
        "peak_gpu_memory_mb": None,
        "torch_peak_allocated_mb": None,
        "peak_process_memory_mb": None,
        "model_size_bytes": None,
    }
    entry.update(lane.extras)

    if not lane.available:
        return entry

    try:
        runner = lane.build()
    except Exception as error:
        entry["skip_reason"] = f"the runner failed to start. {error}"
        return entry

    sampler = GpuSampler()
    try:
        _reset_torch_peak()
        sampler.start()

        entry["control_loop"] = measure_control_loop(
            runner, frames, instructions, warmup=latency_warmup, iterations=latency_iterations
        )
        entry["stages"] = measure_stage_breakdown(
            runner, frames, instructions, iterations=stage_iterations
        )
        for batch_size in batch_sizes:
            measurement = measure_batch_throughput(
                runner, images, tokens, batch_size, iterations=throughput_iterations
            )
            entry["throughput"][str(batch_size)] = measurement

        actions = predict_actions(runner, images, tokens)
        entry["actions"] = actions
        if reference_actions is not None:
            entry["accuracy"] = action_difference(actions, reference_actions)

        if rollout_episodes > 0:
            entry["rollout"] = rollout_success(runner, rollout_episodes, rollout_max_steps)

        entry["power"] = sampler.stop()
        entry["peak_gpu_memory_mb"] = entry["power"].get("peak_gpu_memory_mb", NOT_AVAILABLE)
        entry["torch_peak_allocated_mb"] = _torch_peak_allocated_mb()
        entry["peak_process_memory_mb"] = peak_process_memory_mb()
        entry["model_size_bytes"] = getattr(runner, "size_bytes", None)
        entry["status"] = "measured"
        entry["skip_reason"] = ""
    except Exception as error:
        sampler.stop()
        entry["skip_reason"] = f"the measurement failed. {error}"
    finally:
        sampler.shutdown()
        runner.close()

    return entry


def _build_cells(lanes: list[dict[str, Any]], batch_sizes: Sequence[int]) -> list[dict[str, Any]]:
    """Flatten the sweep into runtime by precision by batch size cells."""

    cells = []
    for entry in lanes:
        for batch_size in batch_sizes:
            measurement = entry["throughput"].get(str(batch_size))
            rollout = entry.get("rollout") or {}
            cells.append(
                {
                    "runtime": entry["runtime"],
                    "device": entry["device"],
                    "precision": entry["precision"],
                    "batch_size": batch_size,
                    "hardware": entry["hardware"],
                    "status": entry["status"] if measurement else "not measured",
                    "skip_reason": entry["skip_reason"],
                    "batch_latency_p50_ms": measurement["batch_latency_p50_ms"] if measurement else None,
                    "samples_per_second": measurement["samples_per_second"] if measurement else None,
                    "control_loop_p50_ms": entry["control_loop"]["p50_ms"]
                    if (batch_size == 1 and entry["control_loop"])
                    else None,
                    "control_loop_p99_ms": entry["control_loop"]["p99_ms"]
                    if (batch_size == 1 and entry["control_loop"])
                    else None,
                    "control_rate_hz": entry["control_loop"]["control_rate_hz"]
                    if (batch_size == 1 and entry["control_loop"])
                    else None,
                    "action_mean_abs_diff_vs_fp32": (entry["accuracy"] or {}).get("mean_abs_diff"),
                    "task_success_rate": rollout.get("overall_success_rate"),
                    "task_success_delta_vs_fp32": rollout.get("success_rate_delta"),
                    "peak_gpu_memory_mb": entry["peak_gpu_memory_mb"],
                    "peak_process_memory_mb": entry["peak_process_memory_mb"],
                    "mean_watts": (entry["power"] or {}).get("mean_watts", NOT_AVAILABLE),
                    "model_size_bytes": entry["model_size_bytes"],
                }
            )
    return cells


def run_sweep(
    onnx_path: str | Path = "checkpoints/minivla.onnx",
    checkpoint_path: str | Path | None = "checkpoints/best.pt",
    demo_dir: str | Path = "data/demos_demo_v2",
    engine_dir: str | Path = DEFAULT_ENGINE_DIR,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    latency_iterations: int = 200,
    latency_warmup: int = 20,
    throughput_iterations: int = 30,
    stage_iterations: int = 100,
    accuracy_samples: int = 128,
    latency_samples: int = 32,
    rollout_episodes: int = 30,
    rollout_max_steps: int = 50,
) -> dict[str, Any]:
    """Run the whole runtime by precision by batch size sweep."""

    from datetime import datetime, timezone

    from src.inference.calibration import calibration_arrays, held_out_frames
    from src.inference.policy import load_minivla

    frames, instructions = held_out_frames(demo_dir, max_samples=latency_samples)
    images, tokens = calibration_arrays(demo_dir, max_samples=accuracy_samples)

    def model_loader():
        model, _ = load_minivla(checkpoint_path, device="cpu")
        return model

    _, model_meta = load_minivla(checkpoint_path, device="cpu")
    lanes = plan_lanes(onnx_path, checkpoint_path, engine_dir, model_loader)

    reference_actions = None
    reference_success = None
    measured: list[dict[str, Any]] = []

    ordered = sorted(lanes, key=lambda lane: 0 if lane.key == REFERENCE_LANE else 1)
    for lane in ordered:
        entry = _measure_lane(
            lane,
            frames,
            instructions,
            images,
            tokens,
            batch_sizes,
            latency_iterations,
            latency_warmup,
            throughput_iterations,
            stage_iterations,
            rollout_episodes,
            rollout_max_steps,
            reference_actions,
        )
        if lane.key == REFERENCE_LANE and entry["status"] == "measured":
            reference_actions = entry["actions"]
            entry["accuracy"] = action_difference(reference_actions, reference_actions)
            if entry.get("rollout"):
                reference_success = entry["rollout"]["overall_success_rate"]
        measured.append(entry)

    for entry in measured:
        if entry.get("rollout") and reference_success is not None:
            entry["rollout"]["success_rate_delta"] = (
                entry["rollout"]["overall_success_rate"] - reference_success
            )
        entry.pop("actions", None)

    order = {lane.key: index for index, lane in enumerate(lanes)}
    measured.sort(key=lambda entry: order.get(entry["key"], 0))

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "provenance": availability.provenance_record(),
        "model": model_meta,
        "reference_lane": REFERENCE_LANE,
        "batch_sizes": list(batch_sizes),
        "settings": {
            "onnx_path": str(onnx_path),
            "checkpoint_path": str(checkpoint_path),
            "demo_dir": str(demo_dir),
            "engine_dir": str(engine_dir),
            "latency_iterations": latency_iterations,
            "latency_warmup": latency_warmup,
            "throughput_iterations": throughput_iterations,
            "accuracy_samples": accuracy_samples,
            "latency_observations": latency_samples,
            "rollout_episodes": rollout_episodes,
            "rollout_max_steps": rollout_max_steps,
        },
        "lanes": measured,
        "cells": _build_cells(measured, batch_sizes),
        "engines": _load_engine_report(engine_dir),
    }

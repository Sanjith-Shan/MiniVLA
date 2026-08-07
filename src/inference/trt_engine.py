"""TensorRT engine building and execution for MiniVLA.

Written against the TensorRT 10.x Python API. tensorrt is imported inside the
functions so importing this module never fails on a machine with no CUDA.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.inference.policy import INPUT_NAMES, OUTPUT_NAMES

DEFAULT_ENGINE_DIR = Path("checkpoints/trt")
PRECISIONS = ("fp32", "fp16", "int8")
DOCKER_IMAGE = "nvcr.io/nvidia/tensorrt:25.01-py3"


class EngineBuildError(RuntimeError):
    pass


def engine_path_for(precision: str, engine_dir: str | Path = DEFAULT_ENGINE_DIR) -> Path:
    return Path(engine_dir) / f"minivla_{precision}.engine"


def _torch_dtype_for(trt_dtype, torch_module):
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: torch_module.float32,
        trt.DataType.HALF: torch_module.float16,
        trt.DataType.INT32: torch_module.int32,
        trt.DataType.INT8: torch_module.int8,
        trt.DataType.BOOL: torch_module.bool,
    }
    for attribute, torch_dtype in (
        ("INT64", torch_module.int64),
        ("BF16", getattr(torch_module, "bfloat16", None)),
        ("UINT8", torch_module.uint8),
    ):
        member = getattr(trt.DataType, attribute, None)
        if member is not None and torch_dtype is not None:
            mapping[member] = torch_dtype
    if trt_dtype not in mapping:
        raise EngineBuildError(f"unsupported tensor dtype {trt_dtype}")
    return mapping[trt_dtype]


def _network_from_onnx(onnx_path: str | Path, logger, builder):
    import tensorrt as trt

    flags = 0
    explicit_batch = getattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH", None)
    if explicit_batch is not None:
        flags |= 1 << int(explicit_batch)
    network = builder.create_network(flags)

    parser = trt.OnnxParser(network, logger)
    data = Path(onnx_path).read_bytes()
    if not parser.parse(data):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise EngineBuildError("the onnx parser rejected the graph. " + " ".join(errors))
    return network


def build_engine(
    onnx_path: str | Path,
    precision: str = "fp32",
    engine_dir: str | Path = DEFAULT_ENGINE_DIR,
    min_batch: int = 1,
    opt_batch: int = 1,
    max_batch: int = 64,
    workspace_bytes: int = 1 << 30,
    calibrator: Any = None,
    calibrator_factory: Callable[[dict[str, Any]], Any] | None = None,
    calibration_batch: int = 8,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Build one serialized engine and report build time and size on disk.

    An int8 build needs a calibrator whose device buffers match the dtypes the
    onnx parser gave the network inputs. Pass calibrator_factory to receive
    those dtypes and build the calibrator against them rather than guessing.
    """

    import tensorrt as trt
    import torch

    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = _network_from_onnx(onnx_path, logger, builder)

    input_dtypes = {}
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        input_dtypes[tensor.name] = _torch_dtype_for(tensor.dtype, torch)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_bytes))

    profile = builder.create_optimization_profile()
    for index in range(network.num_inputs):
        tensor = network.get_input(index)
        tail = list(tensor.shape)[1:]
        profile.set_shape(
            tensor.name,
            [min_batch, *tail],
            [opt_batch, *tail],
            [max_batch, *tail],
        )
    config.add_optimization_profile(profile)

    notes: list[str] = []

    def _platform_has(attribute: str) -> bool:
        """Query a builder capability flag that not every TensorRT release has.

        platform_has_fast_fp16 and platform_has_fast_int8 were removed from the
        Builder in TensorRT 11, where reduced precision support is no longer
        something the builder advertises this way. Treating a missing attribute
        as capable keeps the build working on both the 10 and the 11 series,
        and the only thing lost is an advisory note.
        """
        value = getattr(builder, attribute, None)
        return True if value is None else bool(value)

    if precision == "fp16":
        if not _platform_has("platform_has_fast_fp16"):
            notes.append("this gpu reports no fast fp16 path so the gain may be small")
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        if not _platform_has("platform_has_fast_int8"):
            notes.append("this gpu reports no fast int8 path so the gain may be small")
        if not min_batch <= calibration_batch <= max_batch:
            raise EngineBuildError(
                f"the calibration batch {calibration_batch} falls outside the profile range "
                f"{min_batch} to {max_batch}"
            )
        if calibrator is None and calibrator_factory is not None:
            calibrator = calibrator_factory(input_dtypes)
        if calibrator is None:
            raise EngineBuildError("an int8 build needs a calibrator")
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calibrator

        # tensorrt calibrates at the opt dims of the calibration profile, so this
        # profile is pinned to the exact batch the calibrator hands over
        calibration_profile = builder.create_optimization_profile()
        for index in range(network.num_inputs):
            tensor = network.get_input(index)
            tail = list(tensor.shape)[1:]
            shape = [calibration_batch, *tail]
            calibration_profile.set_shape(tensor.name, shape, shape, shape)
        if not config.set_calibration_profile(calibration_profile):
            raise EngineBuildError("tensorrt rejected the calibration profile")
        notes.append(f"int8 calibration ran at batch {calibration_batch}")

    output = engine_path_for(precision, engine_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not overwrite:
        return {
            "precision": precision,
            "engine_path": str(output),
            "build_seconds": 0.0,
            "size_bytes": output.stat().st_size,
            "reused_existing": True,
            "notes": notes,
        }

    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    build_seconds = time.perf_counter() - started
    if serialized is None:
        raise EngineBuildError(f"tensorrt returned no engine for precision {precision}")

    output.write_bytes(bytes(serialized))
    return {
        "precision": precision,
        "engine_path": str(output),
        "build_seconds": build_seconds,
        "size_bytes": output.stat().st_size,
        "reused_existing": False,
        "min_batch": min_batch,
        "opt_batch": opt_batch,
        "max_batch": max_batch,
        "calibration_batch": calibration_batch if precision == "int8" else None,
        "tensorrt_version": getattr(trt, "__version__", None),
        "network_input_dtypes": {name: str(dtype) for name, dtype in input_dtypes.items()},
        "notes": notes,
    }


class TensorRTRunner:
    """Executes a serialized engine with the TensorRT 10 tensor address API."""

    def __init__(self, engine_path: str | Path) -> None:
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise EngineBuildError("a tensorrt runner needs a visible CUDA device")

        self._torch = torch
        self.engine_path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.ERROR)
        trt.init_libnvinfer_plugins(self.logger, "")
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise EngineBuildError(f"could not deserialize the engine at {self.engine_path}")
        self.context = self.engine.create_execution_context()

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.dtypes: dict[str, Any] = {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            self.dtypes[name] = _torch_dtype_for(self.engine.get_tensor_dtype(name), torch)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self._held: dict[str, Any] = {}

    @property
    def size_bytes(self) -> int:
        return self.engine_path.stat().st_size

    def input_dtypes(self) -> dict[str, Any]:
        return {name: self.dtypes[name] for name in self.input_names}

    def infer(self, images: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        torch = self._torch
        payload = {INPUT_NAMES[0]: images, INPUT_NAMES[1]: tokens}
        stream = torch.cuda.current_stream()

        for name in self.input_names:
            if name not in payload:
                raise EngineBuildError(f"the engine expects an input named {name}")
            tensor = torch.from_numpy(np.ascontiguousarray(payload[name])).to(
                device="cuda", dtype=self.dtypes[name]
            )
            self._held[name] = tensor
            if not self.context.set_input_shape(name, tuple(tensor.shape)):
                raise EngineBuildError(
                    f"the engine rejected shape {tuple(tensor.shape)} for input {name}. "
                    "the batch size may fall outside the optimization profile"
                )
            if not self.context.set_tensor_address(name, int(tensor.data_ptr())):
                raise EngineBuildError(f"could not bind the device buffer for input {name}")

        outputs: dict[str, Any] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            buffer = torch.empty(shape, dtype=self.dtypes[name], device="cuda")
            outputs[name] = buffer
            if not self.context.set_tensor_address(name, int(buffer.data_ptr())):
                raise EngineBuildError(f"could not bind the device buffer for output {name}")

        if not self.context.execute_async_v3(stream.cuda_stream):
            raise EngineBuildError("execute_async_v3 reported a failure")
        stream.synchronize()

        name = OUTPUT_NAMES[0] if OUTPUT_NAMES[0] in outputs else self.output_names[0]
        return outputs[name].float().cpu().numpy()

    def synchronize(self) -> None:
        self._torch.cuda.synchronize()


def missing_tensorrt_message(engine_dir: str | Path = DEFAULT_ENGINE_DIR) -> str:
    """Actionable note printed when TensorRT cannot run on this machine."""

    return (
        "TensorRT is not available here, so no engine was built.\n"
        "Engine builds need an NVIDIA GPU with CUDA and the TensorRT 10 python package.\n"
        f"On a CUDA box run the build inside {DOCKER_IMAGE} which ships TensorRT 10 and cuda python.\n"
        "  docker run --gpus all -it --rm -v $PWD:/workspace -w /workspace \\\n"
        f"    {DOCKER_IMAGE} \\\n"
        "    python scripts/build_trt_engines.py --onnx checkpoints/minivla.onnx\n"
        f"Engines are written to {Path(engine_dir)} and the benchmark picks them up from there."
    )

"""Runtime and hardware detection for the MiniVLA inference lanes.

Every probe in this module is defensive. A missing library or a missing GPU
returns a status object with a printable reason instead of raising, so the
benchmark can report a skipped lane rather than crashing.
"""

from __future__ import annotations

import importlib
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

HARDWARE_UNKNOWN = "unknown hardware"


@dataclass
class RuntimeStatus:
    name: str
    available: bool
    reason: str = ""
    version: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def module_version(module_name: str) -> str | None:
    try:
        module = importlib.import_module(module_name)
    except Exception:
        return None
    version = getattr(module, "__version__", None)
    if version is None:
        return "installed"
    return str(version)


def _run_command(command: list[str], timeout: float = 5.0) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def cpu_model() -> str:
    system = platform.system()
    if system == "Darwin":
        brand = _run_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            return brand
    if system == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    processor = platform.processor()
    return processor or platform.machine() or HARDWARE_UNKNOWN


def torch_cuda_status() -> RuntimeStatus:
    try:
        import torch
    except Exception as error:
        return RuntimeStatus("torch", False, f"torch import failed. {error}")

    if not torch.cuda.is_available():
        return RuntimeStatus(
            "torch.cuda",
            False,
            "no CUDA device is visible to torch on this machine",
            version=torch.__version__,
        )
    return RuntimeStatus(
        "torch.cuda",
        True,
        version=torch.__version__,
        details={"device_count": torch.cuda.device_count()},
    )


def gpu_info() -> dict[str, Any]:
    """Collect GPU name, driver, and CUDA version when a GPU is present."""

    info: dict[str, Any] = {
        "gpu_name": None,
        "gpu_count": 0,
        "driver_version": None,
        "cuda_runtime_version": None,
        "total_memory_bytes": None,
    }
    try:
        import torch
    except Exception:
        return info

    if not torch.cuda.is_available():
        return info

    try:
        properties = torch.cuda.get_device_properties(0)
        info["gpu_name"] = properties.name
        info["total_memory_bytes"] = int(properties.total_memory)
        info["gpu_count"] = torch.cuda.device_count()
        info["cuda_runtime_version"] = torch.version.cuda
    except Exception:
        pass

    driver = _run_command(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )
    if driver:
        info["driver_version"] = driver.splitlines()[0].strip()
    return info


def hardware_label(device: str) -> str:
    """Return the short hardware tag attached to every reported number."""

    if device == "cuda":
        info = gpu_info()
        name = info.get("gpu_name")
        if name:
            return f"{name} (CUDA)"
        return "CUDA GPU (not available)"
    return f"{cpu_model()} (CPU)"


def onnxruntime_status() -> RuntimeStatus:
    try:
        import onnxruntime
    except Exception as error:
        return RuntimeStatus("onnxruntime", False, f"onnxruntime is not installed. {error}")
    providers = list(onnxruntime.get_available_providers())
    return RuntimeStatus(
        "onnxruntime",
        True,
        version=onnxruntime.__version__,
        details={"providers": providers},
    )


def onnxruntime_cuda_status() -> RuntimeStatus:
    base = onnxruntime_status()
    if not base.available:
        return RuntimeStatus("onnxruntime.cuda", False, base.reason)
    providers = base.details.get("providers", [])
    if "CUDAExecutionProvider" not in providers:
        return RuntimeStatus(
            "onnxruntime.cuda",
            False,
            "the installed onnxruntime build has no CUDAExecutionProvider",
            version=base.version,
            details={"providers": providers},
        )
    return RuntimeStatus(
        "onnxruntime.cuda",
        True,
        version=base.version,
        details={"providers": providers},
    )


def openvino_status() -> RuntimeStatus:
    try:
        import openvino as ov
    except Exception as error:
        return RuntimeStatus("openvino", False, f"openvino is not installed. {error}")
    try:
        devices = list(ov.Core().available_devices)
    except Exception as error:
        return RuntimeStatus("openvino", False, f"openvino core failed to start. {error}")
    if "CPU" not in devices:
        return RuntimeStatus(
            "openvino",
            False,
            "the openvino runtime reports no CPU device",
            details={"devices": devices},
        )
    return RuntimeStatus(
        "openvino",
        True,
        version=getattr(ov, "__version__", None),
        details={"devices": devices},
    )


def tensorrt_status() -> RuntimeStatus:
    try:
        import tensorrt as trt
    except Exception as error:
        return RuntimeStatus(
            "tensorrt",
            False,
            f"tensorrt is not installed on this machine. {error}",
        )
    cuda = torch_cuda_status()
    if not cuda.available:
        return RuntimeStatus(
            "tensorrt",
            False,
            "tensorrt is installed but no CUDA device is visible",
            version=getattr(trt, "__version__", None),
        )
    return RuntimeStatus("tensorrt", True, version=getattr(trt, "__version__", None))


def nvml_status() -> RuntimeStatus:
    for module_name in ("pynvml", "nvidia_ml_py"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        try:
            module.nvmlInit()
        except Exception as error:
            return RuntimeStatus("nvml", False, f"nvml failed to initialize. {error}")
        try:
            module.nvmlShutdown()
        except Exception:
            pass
        return RuntimeStatus("nvml", True, version=module_version(module_name))
    return RuntimeStatus(
        "nvml",
        False,
        "no nvml python binding is installed so power draw is not available",
    )


def describe_runtimes() -> dict[str, RuntimeStatus]:
    return {
        "torch_cpu": RuntimeStatus("torch.cpu", True, version=module_version("torch")),
        "torch_cuda": torch_cuda_status(),
        "onnxruntime_cpu": onnxruntime_status(),
        "onnxruntime_cuda": onnxruntime_cuda_status(),
        "openvino_cpu": openvino_status(),
        "tensorrt": tensorrt_status(),
        "nvml": nvml_status(),
    }


def provenance_record() -> dict[str, Any]:
    """Full hardware and software record stamped onto every artifact."""

    statuses = describe_runtimes()
    record: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": cpu_model(),
        "python_version": sys.version.split()[0],
        "cpu_hardware_label": hardware_label("cpu"),
        "gpu_hardware_label": hardware_label("cuda"),
        "libraries": {
            "torch": module_version("torch"),
            "torchvision": module_version("torchvision"),
            "numpy": module_version("numpy"),
            "onnx": module_version("onnx"),
            "onnxruntime": module_version("onnxruntime"),
            "openvino": module_version("openvino"),
            "tensorrt": module_version("tensorrt"),
            "pybullet": module_version("pybullet"),
        },
        "runtimes": {key: value.to_dict() for key, value in statuses.items()},
    }
    record.update(gpu_info())
    return record

"""GPU power and memory sampling through NVML.

When no NVML binding or no GPU is present the sampler stays inert and every
reading comes back as not available rather than as a guess.
"""

from __future__ import annotations

import importlib
import threading
import time
from typing import Any

NOT_AVAILABLE = "not available"


def _load_nvml():
    for module_name in ("pynvml", "nvidia_ml_py"):
        try:
            return importlib.import_module(module_name)
        except Exception:
            continue
    return None


class GpuSampler:
    """Samples power draw and used memory on a background thread."""

    def __init__(self, device_index: int = 0, interval: float = 0.02) -> None:
        self.device_index = device_index
        self.interval = interval
        self.available = False
        self.reason = "nvml was not started"
        self._nvml = None
        self._handle = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._watts: list[float] = []
        self._memory: list[int] = []
        self._elapsed = 0.0

        module = _load_nvml()
        if module is None:
            self.reason = "no nvml python binding is installed"
            return
        try:
            module.nvmlInit()
            self._handle = module.nvmlDeviceGetHandleByIndex(device_index)
            self._nvml = module
            self.available = True
            self.reason = ""
        except Exception as error:
            self.reason = f"nvml could not open the device. {error}"

    def _sample_once(self) -> None:
        try:
            milliwatts = self._nvml.nvmlDeviceGetPowerUsage(self._handle)
            self._watts.append(float(milliwatts) / 1000.0)
        except Exception:
            pass
        try:
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            self._memory.append(int(memory.used))
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def start(self) -> None:
        if not self.available:
            return
        self._watts = []
        self._memory = []
        self._stop.clear()
        self._started_at = time.perf_counter()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        if not self.available:
            return {
                "available": False,
                "reason": self.reason,
                "mean_watts": NOT_AVAILABLE,
                "peak_watts": NOT_AVAILABLE,
                "energy_joules": NOT_AVAILABLE,
                "peak_gpu_memory_mb": NOT_AVAILABLE,
            }
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._elapsed = time.perf_counter() - getattr(self, "_started_at", time.perf_counter())

        mean_watts = sum(self._watts) / len(self._watts) if self._watts else None
        peak_watts = max(self._watts) if self._watts else None
        peak_memory = max(self._memory) if self._memory else None
        return {
            "available": True,
            "reason": "",
            "samples": len(self._watts),
            "window_seconds": self._elapsed,
            "mean_watts": mean_watts if mean_watts is not None else NOT_AVAILABLE,
            "peak_watts": peak_watts if peak_watts is not None else NOT_AVAILABLE,
            "energy_joules": (mean_watts * self._elapsed) if mean_watts is not None else NOT_AVAILABLE,
            "peak_gpu_memory_mb": (peak_memory / (1024 * 1024)) if peak_memory is not None else NOT_AVAILABLE,
        }

    def shutdown(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

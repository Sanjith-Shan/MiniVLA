"""Markdown and chart rendering for the inference sweep.

Every table cell carries the hardware that produced it. A cell that was not
measured says not yet run and names the reason, so nothing in the report can be
mistaken for a number that was never taken.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

NOT_RUN = "not yet run"


def _format_number(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return NOT_RUN
    if isinstance(value, str):
        return value
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _megabytes(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return NOT_RUN
    return f"{value / (1024 * 1024):.2f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["------"] * len(header)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def control_loop_table(results: dict[str, Any]) -> str:
    rows = []
    for entry in results["lanes"]:
        loop = entry.get("control_loop")
        if entry["status"] != "measured" or not loop:
            rows.append(
                [
                    entry["display"],
                    entry["precision"],
                    entry["hardware"],
                    NOT_RUN,
                    NOT_RUN,
                    NOT_RUN,
                    entry.get("skip_reason", "") or "not measured",
                ]
            )
            continue
        rows.append(
            [
                entry["display"],
                entry["precision"],
                entry["hardware"],
                _format_number(loop["p50_ms"], 3),
                _format_number(loop["p99_ms"], 3),
                _format_number(loop["control_rate_hz"], 1),
                "measured",
            ]
        )
    return _table(
        ["Runtime", "Precision", "Hardware", "p50 ms", "p99 ms", "Control rate Hz", "Status"],
        rows,
    )


def throughput_table(results: dict[str, Any]) -> str:
    batch_sizes = results["batch_sizes"]
    header = ["Runtime", "Precision", "Hardware"] + [
        f"batch {size} samples per second" for size in batch_sizes
    ]
    rows = []
    for entry in results["lanes"]:
        cells = []
        for size in batch_sizes:
            cell = entry["throughput"].get(str(size))
            cells.append(_format_number(cell["samples_per_second"], 1) if cell else NOT_RUN)
        rows.append([entry["display"], entry["precision"], entry["hardware"]] + cells)
    return _table(header, rows)


def accuracy_table(results: dict[str, Any]) -> str:
    rows = []
    for entry in results["lanes"]:
        accuracy = entry.get("accuracy") or {}
        rollout = entry.get("rollout") or {}
        success = rollout.get("overall_success_rate")
        delta = rollout.get("success_rate_delta")
        rows.append(
            [
                entry["display"],
                entry["precision"],
                entry["hardware"],
                _format_number(accuracy.get("mean_abs_diff"), 6),
                _format_number(accuracy.get("max_abs_diff"), 6),
                f"{success * 100:.1f}%" if isinstance(success, (int, float)) else NOT_RUN,
                f"{delta * 100:+.1f} pts" if isinstance(delta, (int, float)) else NOT_RUN,
                _megabytes(entry.get("model_size_bytes")),
            ]
        )
    return _table(
        [
            "Runtime",
            "Precision",
            "Hardware",
            "Action MAD vs fp32",
            "Action max diff",
            "Task success",
            "Success delta",
            "Model MB on disk",
        ],
        rows,
    )


def resource_table(results: dict[str, Any]) -> str:
    rows = []
    for entry in results["lanes"]:
        power = entry.get("power") or {}
        rows.append(
            [
                entry["display"],
                entry["precision"],
                entry["hardware"],
                _format_number(entry.get("peak_gpu_memory_mb"), 1),
                _format_number(entry.get("peak_process_memory_mb"), 1),
                _format_number(power.get("mean_watts"), 1),
                _format_number(power.get("peak_watts"), 1),
            ]
        )
    return _table(
        [
            "Runtime",
            "Precision",
            "Hardware",
            "Peak GPU memory MB",
            "Peak process memory MB",
            "Mean watts",
            "Peak watts",
        ],
        rows,
    )


def engine_table(results: dict[str, Any]) -> str:
    engines = results.get("engines") or {}
    builds = engines.get("builds") or []
    if not builds:
        return (
            "No TensorRT engines were built for this run. "
            f"{engines.get('reason', 'TensorRT was not available.')}\n"
        )
    rows = []
    for build in builds:
        rows.append(
            [
                build.get("precision", "?"),
                engines.get("hardware", "unknown hardware"),
                _format_number(build.get("build_seconds"), 1),
                _megabytes(build.get("size_bytes")),
                ", ".join(build.get("notes") or []) or "clean build",
            ]
        )
    return _table(
        ["Precision", "Hardware", "Build seconds", "Engine MB on disk", "Notes"],
        rows,
    )


def provenance_block(results: dict[str, Any]) -> str:
    record = results["provenance"]
    libraries = record.get("libraries", {})
    lines = [
        f"- Platform {record.get('platform')}",
        f"- CPU {record.get('processor')}",
        f"- GPU {record.get('gpu_name') or 'none visible'}",
        f"- NVIDIA driver {record.get('driver_version') or 'not available'}",
        f"- CUDA runtime {record.get('cuda_runtime_version') or 'not available'}",
        f"- TensorRT {libraries.get('tensorrt') or 'not installed'}",
        f"- Python {record.get('python_version')}",
        f"- torch {libraries.get('torch')}, onnxruntime {libraries.get('onnxruntime')}, "
        f"openvino {libraries.get('openvino')}, onnx {libraries.get('onnx')}",
    ]
    return "\n".join(lines) + "\n"


def skipped_block(results: dict[str, Any]) -> str:
    skipped = [entry for entry in results["lanes"] if entry["status"] != "measured"]
    if not skipped:
        return "Every planned lane ran on this machine.\n"
    lines = []
    for entry in skipped:
        lines.append(
            f"- {entry['display']} at {entry['precision']} was skipped. {entry['skip_reason']}"
        )
    return "\n".join(lines) + "\n"


def render_markdown(results: dict[str, Any]) -> str:
    record = results["provenance"]
    gpu_present = bool(record.get("gpu_name"))
    sections = [
        "# MiniVLA Inference Optimization Report",
        "",
        f"Generated {results['generated_at']} on {record.get('cpu_hardware_label')}.",
        "",
        "## Hardware and software provenance",
        "",
        provenance_block(results),
        "## Control loop latency, the headline number",
        "",
        "This is the full observation to action path at batch size one. It covers image "
        "preprocessing, vision encoding, language encoding, fusion, action decoding, and "
        "action postprocessing. The control rate is derived from the p50 latency.",
        "",
        control_loop_table(results),
        "## Control loop stage breakdown",
        "",
        stage_table(results),
        "## Batched encoder throughput, the offline number",
        "",
        "These rows are a batched offline measurement. They are not the control loop number "
        "and a robot does not see them.",
        "",
        throughput_table(results),
        "## Accuracy against the fp32 reference",
        "",
        "Action MAD is the mean absolute difference against the fp32 PyTorch reference on a "
        "fixed set of held out observations. Task success comes from running rollouts through "
        "the existing evaluation harness with each lane swapped in as the policy.",
        "",
        accuracy_table(results),
        "## Memory and power",
        "",
        resource_table(results),
        "## TensorRT engine builds",
        "",
        engine_table(results),
        "## Lanes that did not run",
        "",
        skipped_block(results),
        "## Reading these numbers",
        "",
        notes_block(results, gpu_present),
        "## Filling in the GPU rows",
        "",
        run_on_gpu_block(),
    ]
    return "\n".join(sections)


def stage_table(results: dict[str, Any]) -> str:
    rows = []
    for entry in results["lanes"]:
        stages = entry.get("stages") or {}
        rows.append(
            [
                entry["display"],
                entry["precision"],
                entry["hardware"],
                _format_number(stages.get("preprocess_ms_p50"), 3),
                _format_number(stages.get("model_ms_p50"), 3),
                _format_number(stages.get("postprocess_ms_p50"), 3),
            ]
        )
    return _table(
        ["Runtime", "Precision", "Hardware", "Preprocess ms p50", "Model ms p50", "Postprocess ms p50"],
        rows,
    )


def backbone_note(results: dict[str, Any]) -> str:
    """State which vision tower was exported and what that implies for fp16."""

    backbone = (results.get("model") or {}).get("vision_backbone", "unknown")
    if backbone == "resnet18":
        return (
            "- This export carries the frozen ResNet 18 tower in front of a compact fusion trunk. "
            "Dense convolution dominates the cost, so the model is compute bound rather than "
            "memory bound and fp16 should behave conventionally and land near a two times "
            "speedup. The table reports whatever the measurement actually shows."
        )
    return (
        f"- This export carries the {backbone} vision tower, which is what the checkpoint in this "
        "repo holds. Its cost is elementwise work across the image rather than dense matrix "
        "multiplies, so it is a weaker fp16 candidate than the ResNet 18 configuration. With the "
        "ResNet 18 tower the model is compute bound and fp16 should behave conventionally and "
        "land near a two times speedup. Export with a ResNet checkpoint to measure that case. "
        "The table reports whatever the measurement actually shows."
    )


def run_on_gpu_block() -> str:
    """The commands that fill in the rows this machine could not measure."""

    lines = [
        "The CUDA and TensorRT rows are filled in by running the same three scripts on a machine "
        "with an NVIDIA GPU. The TensorRT container already carries TensorRT 10 and cuda python.",
        "",
        "```bash",
        "docker run --gpus all -it --rm -v $PWD:/workspace -w /workspace \\",
        "  nvcr.io/nvidia/tensorrt:25.01-py3 bash",
        "pip install -r requirements.txt onnxruntime-gpu nvidia-ml-py",
        "python scripts/export_onnx.py --checkpoint checkpoints/best.pt",
        "python scripts/build_trt_engines.py --onnx checkpoints/minivla.onnx",
        "python scripts/run_inference_benchmark.py",
        "```",
    ]
    return "\n".join(lines) + "\n"


def notes_block(results: dict[str, Any], gpu_present: bool) -> str:
    lines = [
        "- Every number above is labeled with the hardware that produced it. "
        "Nothing is estimated and nothing is carried over from another machine.",
        "- OpenVINO is a CPU lane. It is not a like for like comparison against a GPU runtime "
        "and it appears here as the second CPU backend, not as a GPU alternative.",
        "- ONNX Runtime lanes run the exported graph at fp32. The CUDA execution provider row "
        "is the GPU counterpart of the CPU execution provider row.",
        backbone_note(results),
        "- GPU timings use stream synchronization before the clock is read, so they are real "
        "elapsed times rather than async queue artifacts.",
    ]
    if not gpu_present:
        lines.append(
            "- No NVIDIA GPU was visible on this machine, so every CUDA and TensorRT row says "
            "not yet run. Those rows are pending GPU hardware and were not estimated."
        )
    return "\n".join(lines) + "\n"


def save_charts(results: dict[str, Any], output_dir: str | Path) -> list[str]:
    """Write the latency and throughput charts. Missing lanes are left out."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    measured = [entry for entry in results["lanes"] if entry.get("control_loop")]
    hardware = results["provenance"].get("cpu_hardware_label", "unknown hardware")

    if measured:
        labels = [f"{entry['display']} {entry['precision']}" for entry in measured]
        p50 = [entry["control_loop"]["p50_ms"] for entry in measured]
        p99 = [entry["control_loop"]["p99_ms"] for entry in measured]
        positions = range(len(labels))
        figure, axis = plt.subplots(figsize=(9, 4.5))
        axis.barh([position + 0.2 for position in positions], p50, height=0.38, label="p50")
        axis.barh([position - 0.2 for position in positions], p99, height=0.38, label="p99")
        axis.set_yticks(list(positions))
        axis.set_yticklabels(labels, fontsize=8)
        axis.set_xlabel("control loop latency in milliseconds")
        axis.set_title(f"MiniVLA end to end action latency on {hardware}", fontsize=10)
        axis.legend()
        figure.tight_layout()
        path = directory / "control_loop_latency.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        written.append(str(path))

        figure, axis = plt.subplots(figsize=(9, 4.5))
        rates = [entry["control_loop"]["control_rate_hz"] for entry in measured]
        axis.barh(list(positions), rates, height=0.6, color="#3b7dd8")
        axis.set_yticks(list(positions))
        axis.set_yticklabels(labels, fontsize=8)
        axis.set_xlabel("achievable control rate in hertz")
        axis.set_title(f"MiniVLA control rate on {hardware}", fontsize=10)
        figure.tight_layout()
        path = directory / "control_rate_hz.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        written.append(str(path))

    throughput_lanes = [entry for entry in results["lanes"] if entry.get("throughput")]
    if throughput_lanes:
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for entry in throughput_lanes:
            sizes = sorted(int(key) for key in entry["throughput"])
            if not sizes:
                continue
            values = [entry["throughput"][str(size)]["samples_per_second"] for size in sizes]
            axis.plot(sizes, values, marker="o", label=f"{entry['display']} {entry['precision']}")
        axis.set_xlabel("batch size")
        axis.set_ylabel("samples per second")
        axis.set_title(f"MiniVLA offline batched throughput on {hardware}", fontsize=10)
        axis.legend(fontsize=8)
        axis.grid(alpha=0.3)
        figure.tight_layout()
        path = directory / "batched_throughput.png"
        figure.savefig(path, dpi=140)
        plt.close(figure)
        written.append(str(path))

    return written

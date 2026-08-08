from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import availability
from src.inference.benchmark import _measure_lane, plan_lanes
from src.inference.export import check_onnx_graph, export_onnx, verify_onnx_export
from src.inference.policy import (
    NormalizedVLA,
    load_minivla,
    postprocess_action,
    preprocess_image,
    preprocess_instruction,
    sample_batch,
)
from src.inference.trt_engine import DOCKER_IMAGE, engine_path_for, missing_tensorrt_message

DEMO_DIR = ROOT / "data" / "demos_demo_v2"


@pytest.fixture(scope="module")
def reference_checkpoint(tmp_path_factory) -> Path:
    """One fixed set of weights so every lane in the tests compares like for like."""

    torch.manual_seed(1234)
    model, _ = load_minivla(None)
    path = tmp_path_factory.mktemp("checkpoint") / "reference.pt"
    torch.save({"model_state_dict": model.state_dict()}, path)
    return path


@pytest.fixture(scope="module")
def exported_onnx(tmp_path_factory, reference_checkpoint: Path) -> Path:
    output = tmp_path_factory.mktemp("onnx") / "minivla.onnx"
    export_onnx(checkpoint_path=reference_checkpoint, output_path=output)
    return output


def test_availability_detection_is_sane() -> None:
    statuses = availability.describe_runtimes()

    assert statuses["torch_cpu"].available
    for status in statuses.values():
        assert isinstance(status.available, bool)
        if not status.available:
            assert status.reason, f"{status.name} is unavailable with no stated reason"


def test_provenance_record_carries_hardware_and_libraries() -> None:
    record = availability.provenance_record()

    for key in ("platform", "processor", "python_version", "libraries", "runtimes"):
        assert key in record
    assert record["libraries"]["torch"]
    assert record["cpu_hardware_label"].endswith("(CPU)")


def test_inference_package_imports_without_tensorrt() -> None:
    import src.inference.calibration as calibration
    import src.inference.trt_engine as trt_engine

    assert callable(calibration.make_int8_calibrator)
    assert engine_path_for("fp16", "checkpoints/trt").name == "minivla_fp16.engine"
    assert trt_engine.PRECISIONS == ("fp32", "fp16", "int8")


def test_missing_tensorrt_message_names_the_docker_image() -> None:
    message = missing_tensorrt_message()

    assert DOCKER_IMAGE in message
    assert "build_trt_engines.py" in message


def test_export_wrapper_matches_eager_model(reference_checkpoint: Path) -> None:
    model, _ = load_minivla(reference_checkpoint)
    wrapper = NormalizedVLA(model).eval()
    images, tokens = sample_batch(4, seed=3)

    with torch.no_grad():
        eager = model(torch.from_numpy(images), torch.from_numpy(tokens))
        wrapped = wrapper(torch.from_numpy(images), torch.from_numpy(tokens))

    assert torch.allclose(eager, wrapped, atol=1e-6)


def test_onnx_export_round_trips(exported_onnx: Path, reference_checkpoint: Path) -> None:
    verification = verify_onnx_export(exported_onnx, checkpoint_path=reference_checkpoint)

    assert verification["passed"]
    assert verification["max_abs_diff"] < 1e-4


def test_onnx_graph_is_self_contained_and_batch_dynamic(exported_onnx: Path) -> None:
    graph = check_onnx_graph(exported_onnx)
    inputs = {tensor["name"]: tensor["shape"] for tensor in graph["inputs"]}

    assert set(inputs) == {"image", "instruction_tokens"}
    assert inputs["image"] == ["batch", 3, 128, 128]
    assert inputs["instruction_tokens"] == ["batch", 12]
    assert graph["outputs"][0]["shape"] == ["batch", 4]
    assert graph["initializer_count"] > 0


def test_preprocessing_produces_the_model_input_layout() -> None:
    frame = (np.random.default_rng(0).random((128, 128, 3)) * 255).astype(np.uint8)

    image = preprocess_image(frame)
    tokens = preprocess_instruction("pick up the red block")

    assert image.shape == (1, 3, 128, 128)
    assert image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    assert tokens.shape == (1, 12)
    assert tokens.dtype == np.int64


def test_postprocessing_bounds_the_action() -> None:
    action = postprocess_action(np.array([9.0, -9.0, 0.01, 0.9], dtype=np.float32))

    assert action.shape == (4,)
    assert action[0] == pytest.approx(0.05)
    assert action[1] == pytest.approx(-0.05)
    assert action[3] in (0.0, 1.0)


def test_cpu_runtimes_agree_with_eager_pytorch(
    exported_onnx: Path, reference_checkpoint: Path
) -> None:
    from src.inference.runners import OnnxRuntimeRunner, TorchRunner

    model, _ = load_minivla(reference_checkpoint)
    reference = TorchRunner(model, "cpu", "fp32")
    frame = (np.random.default_rng(5).random((128, 128, 3)) * 255).astype(np.uint8)
    instruction = "push the blue block to the right"

    expected = reference.predict_action(frame, instruction)
    produced = OnnxRuntimeRunner(exported_onnx).predict_action(frame, instruction)

    assert np.allclose(expected, produced, atol=1e-4)


def test_openvino_lane_matches_eager_when_installed(
    exported_onnx: Path, reference_checkpoint: Path
) -> None:
    pytest.importorskip("openvino")
    from src.inference.runners import OpenVINORunner, TorchRunner

    model, _ = load_minivla(reference_checkpoint)
    frame = (np.random.default_rng(6).random((128, 128, 3)) * 255).astype(np.uint8)
    instruction = "stack the green block on the yellow block"

    expected = TorchRunner(model, "cpu", "fp32").predict_action(frame, instruction)
    produced = OpenVINORunner(exported_onnx).predict_action(frame, instruction)

    assert np.allclose(expected, produced, atol=1e-4)


def test_runner_policy_drives_the_existing_rollout_harness(exported_onnx: Path) -> None:
    from src.env.tabletop import TabletopEnv
    from src.eval.rollout import evaluate
    from src.inference.runners import OnnxRuntimeRunner, RunnerPolicy

    env = TabletopEnv(render=False, seed=1)
    try:
        summary = evaluate(
            RunnerPolicy(OnnxRuntimeRunner(exported_onnx)),
            env,
            num_episodes=2,
            max_steps=5,
            device="cpu",
        )
    finally:
        env.close()

    assert summary["rows"]
    assert 0.0 <= summary["rows"][-1]["success_rate"] <= 1.0


def test_every_planned_lane_is_either_available_or_explained() -> None:
    def loader():
        return load_minivla(None)[0]

    lanes = plan_lanes("checkpoints/minivla.onnx", None, "checkpoints/trt", loader)
    keys = {lane.key for lane in lanes}

    assert {"pytorch_cpu_fp32", "pytorch_cuda_fp16", "tensorrt_int8"} <= keys
    for lane in lanes:
        assert lane.available or lane.skip_reason, f"{lane.key} is unavailable with no reason"


def test_missing_onnx_file_is_reported_not_raised() -> None:
    lanes = plan_lanes("checkpoints/does_not_exist.onnx", None, "checkpoints/trt", None)
    by_key = {lane.key: lane for lane in lanes}

    assert not by_key["onnxruntime_cpu_fp32"].available
    assert "does not exist" in by_key["onnxruntime_cpu_fp32"].skip_reason


def test_skipped_lane_returns_a_record_rather_than_crashing() -> None:
    lanes = plan_lanes("checkpoints/does_not_exist.onnx", None, "checkpoints/trt", None)
    lane = next(item for item in lanes if item.key == "tensorrt_fp16")

    entry = _measure_lane(
        lane,
        frames=[],
        instructions=[],
        images=np.zeros((1, 3, 128, 128), dtype=np.float32),
        tokens=np.zeros((1, 12), dtype=np.int64),
        batch_sizes=(1,),
        latency_iterations=1,
        latency_warmup=0,
        throughput_iterations=1,
        stage_iterations=1,
        rollout_episodes=0,
        rollout_max_steps=1,
        reference_actions=None,
    )

    assert entry["status"] == "skipped"
    assert entry["skip_reason"]
    assert entry["control_loop"] is None


def test_power_sampler_degrades_cleanly_without_nvml() -> None:
    from src.inference.power import GpuSampler

    sampler = GpuSampler()
    sampler.start()
    reading = sampler.stop()
    sampler.shutdown()

    if not reading["available"]:
        assert reading["reason"]
        assert reading["mean_watts"] == "not available"
        assert reading["peak_gpu_memory_mb"] == "not available"


@pytest.mark.skipif(not DEMO_DIR.exists(), reason="collected demonstrations are not present")
def test_calibration_draws_from_the_held_out_split() -> None:
    from src.data.dataset import split_trajectory_files
    from src.inference.calibration import calibration_arrays, held_out_frames, iter_calibration_batches

    _, val_files = split_trajectory_files(DEMO_DIR, val_fraction=0.1, seed=42)
    assert val_files

    frames, instructions = held_out_frames(DEMO_DIR, max_samples=16)
    images, tokens = calibration_arrays(DEMO_DIR, max_samples=16)

    assert len(frames) == len(instructions) == 16
    assert frames[0].shape == (128, 128, 3)
    assert images.shape == (16, 3, 128, 128)
    assert tokens.shape == (16, 12)
    assert 0.0 <= images.min() and images.max() <= 1.0
    assert len(list(iter_calibration_batches(images, tokens, 8))) == 2


def test_engine_build_script_exits_zero_without_tensorrt(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_trt_engines.py"),
            "--engine-dir",
            str(tmp_path / "trt"),
        ],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )

    assert completed.returncode == 0
    if not availability.tensorrt_status().available:
        assert DOCKER_IMAGE in completed.stdout
        assert (tmp_path / "trt" / "build_report.json").exists()


def test_tensorrt_runner_is_importable_only_with_cuda() -> None:
    pytest.importorskip("tensorrt")
    from src.inference.trt_engine import TensorRTRunner

    assert TensorRTRunner is not None


def test_torch_cuda_lanes_run_when_a_gpu_is_present(reference_checkpoint: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device is visible to torch")
    from src.inference.runners import TorchRunner

    model, _ = load_minivla(reference_checkpoint)
    frame = (np.random.default_rng(7).random((128, 128, 3)) * 255).astype(np.uint8)

    expected = TorchRunner(model, "cpu", "fp32").predict_action(frame, "pick up the red block")
    produced = TorchRunner(model, "cuda", "fp32").predict_action(frame, "pick up the red block")

    assert np.allclose(expected, produced, atol=1e-4)

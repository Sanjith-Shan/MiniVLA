# MiniVLA Inference Optimization Report

Generated 2026-08-28 00:44:52 UTC on Apple M3 Pro (CPU).

## Hardware and software provenance

- Platform macOS-26.5.1-arm64-arm-64bit
- CPU Apple M3 Pro
- GPU none visible
- NVIDIA driver not available
- CUDA runtime not available
- TensorRT not installed
- Python 3.12.7
- torch 2.8.0, onnxruntime 1.22.0, openvino 2026.2.1-21919-ede283a88e3-releases/2026/2, onnx 1.22.0

## Control loop latency, the headline number

This is the full observation to action path at batch size one. It covers image preprocessing, vision encoding, language encoding, fusion, action decoding, and action postprocessing. The control rate is derived from the p50 latency.

| Runtime | Precision | Hardware | p50 ms | p99 ms | Control rate Hz | Status |
|------|------|------|------|------|------|------|
| PyTorch eager CPU | fp32 | Apple M3 Pro (CPU) | 5.446 | 137.668 | 183.6 | measured |
| PyTorch eager CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | no CUDA device is visible to torch on this machine |
| PyTorch eager CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | no CUDA device is visible to torch on this machine |
| ONNX Runtime CPU EP | fp32 | Apple M3 Pro (CPU) | 1.620 | 68.376 | 617.3 | measured |
| ONNX Runtime CUDA EP | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | the installed onnxruntime build has no CUDAExecutionProvider |
| OpenVINO CPU | fp32 | Apple M3 Pro (CPU) | 3.689 | 95.461 | 271.1 | measured |
| TensorRT CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | tensorrt is not installed on this machine. No module named 'tensorrt' |
| TensorRT CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | tensorrt is not installed on this machine. No module named 'tensorrt' |
| TensorRT CUDA | int8 | CUDA GPU (not available) | not yet run | not yet run | not yet run | tensorrt is not installed on this machine. No module named 'tensorrt' |

## Control loop stage breakdown

| Runtime | Precision | Hardware | Preprocess ms p50 | Model ms p50 | Postprocess ms p50 |
|------|------|------|------|------|------|
| PyTorch eager CPU | fp32 | Apple M3 Pro (CPU) | 0.176 | 3.710 | 0.075 |
| PyTorch eager CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run |
| PyTorch eager CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run |
| ONNX Runtime CPU EP | fp32 | Apple M3 Pro (CPU) | 0.219 | 1.687 | 0.070 |
| ONNX Runtime CUDA EP | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run |
| OpenVINO CPU | fp32 | Apple M3 Pro (CPU) | 0.220 | 3.627 | 0.071 |
| TensorRT CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run |
| TensorRT CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run |
| TensorRT CUDA | int8 | CUDA GPU (not available) | not yet run | not yet run | not yet run |

## Batched encoder throughput, the offline number

These rows are a batched offline measurement. They are not the control loop number and a robot does not see them.

| Runtime | Precision | Hardware | batch 1 samples per second |
|------|------|------|------|
| PyTorch eager CPU | fp32 | Apple M3 Pro (CPU) | 93.4 |
| PyTorch eager CUDA | fp32 | CUDA GPU (not available) | not yet run |
| PyTorch eager CUDA | fp16 | CUDA GPU (not available) | not yet run |
| ONNX Runtime CPU EP | fp32 | Apple M3 Pro (CPU) | 570.3 |
| ONNX Runtime CUDA EP | fp32 | CUDA GPU (not available) | not yet run |
| OpenVINO CPU | fp32 | Apple M3 Pro (CPU) | 149.4 |
| TensorRT CUDA | fp32 | CUDA GPU (not available) | not yet run |
| TensorRT CUDA | fp16 | CUDA GPU (not available) | not yet run |
| TensorRT CUDA | int8 | CUDA GPU (not available) | not yet run |

## Accuracy against the fp32 reference

Action MAD is the mean absolute difference against the fp32 PyTorch reference on a fixed set of held out observations. Task success comes from running rollouts through the existing evaluation harness with each lane swapped in as the policy.

| Runtime | Precision | Hardware | Action MAD vs fp32 | Action max diff | Task success | Success delta | Model MB on disk |
|------|------|------|------|------|------|------|------|
| PyTorch eager CPU | fp32 | Apple M3 Pro (CPU) | 0.000000 | 0.000000 | not yet run | not yet run | 1.31 |
| PyTorch eager CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |
| PyTorch eager CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |
| ONNX Runtime CPU EP | fp32 | Apple M3 Pro (CPU) | 0.000000 | 0.000005 | not yet run | not yet run | 1.34 |
| ONNX Runtime CUDA EP | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |
| OpenVINO CPU | fp32 | Apple M3 Pro (CPU) | 0.000000 | 0.000003 | not yet run | not yet run | 1.34 |
| TensorRT CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |
| TensorRT CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |
| TensorRT CUDA | int8 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run | not yet run |

## Memory and power

| Runtime | Precision | Hardware | Peak GPU memory MB | Peak process memory MB | Mean watts | Peak watts |
|------|------|------|------|------|------|------|
| PyTorch eager CPU | fp32 | Apple M3 Pro (CPU) | not available | 177.6 | not available | not available |
| PyTorch eager CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |
| PyTorch eager CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |
| ONNX Runtime CPU EP | fp32 | Apple M3 Pro (CPU) | not available | 177.6 | not available | not available |
| ONNX Runtime CUDA EP | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |
| OpenVINO CPU | fp32 | Apple M3 Pro (CPU) | not available | 205.3 | not available | not available |
| TensorRT CUDA | fp32 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |
| TensorRT CUDA | fp16 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |
| TensorRT CUDA | int8 | CUDA GPU (not available) | not yet run | not yet run | not yet run | not yet run |

## TensorRT engine builds

No TensorRT engines were built for this run. tensorrt is not installed on this machine. No module named 'tensorrt'

## Lanes that did not run

- PyTorch eager CUDA at fp32 was skipped. no CUDA device is visible to torch on this machine
- PyTorch eager CUDA at fp16 was skipped. no CUDA device is visible to torch on this machine
- ONNX Runtime CUDA EP at fp32 was skipped. the installed onnxruntime build has no CUDAExecutionProvider
- TensorRT CUDA at fp32 was skipped. tensorrt is not installed on this machine. No module named 'tensorrt'
- TensorRT CUDA at fp16 was skipped. tensorrt is not installed on this machine. No module named 'tensorrt'
- TensorRT CUDA at int8 was skipped. tensorrt is not installed on this machine. No module named 'tensorrt'

## Reading these numbers

- Every number above is labeled with the hardware that produced it. Nothing is estimated and nothing is carried over from another machine.
- OpenVINO is a CPU lane. It is not a like for like comparison against a GPU runtime and it appears here as the second CPU backend, not as a GPU alternative.
- ONNX Runtime lanes run the exported graph at fp32. The CUDA execution provider row is the GPU counterpart of the CPU execution provider row.
- This export carries the fallback_cnn vision tower, which is what the checkpoint in this repo holds. Its cost is elementwise work across the image rather than dense matrix multiplies, so it is a weaker fp16 candidate than the ResNet 18 configuration. With the ResNet 18 tower the model is compute bound and fp16 should behave conventionally and land near a two times speedup. Export with a ResNet checkpoint to measure that case. The table reports whatever the measurement actually shows.
- GPU timings use stream synchronization before the clock is read, so they are real elapsed times rather than async queue artifacts.
- No NVIDIA GPU was visible on this machine, so every CUDA and TensorRT row says not yet run. Those rows are pending GPU hardware and were not estimated.

## Filling in the GPU rows

The CUDA and TensorRT rows are filled in by running the same three scripts on a machine with an NVIDIA GPU. The TensorRT container already carries TensorRT 10 and cuda python.

```bash
docker run --gpus all -it --rm -v $PWD:/workspace -w /workspace \
  nvcr.io/nvidia/tensorrt:25.01-py3 bash
pip install -r requirements.txt onnxruntime-gpu nvidia-ml-py
python scripts/export_onnx.py --checkpoint checkpoints/best.pt
python scripts/build_trt_engines.py --onnx checkpoints/minivla.onnx
python scripts/run_inference_benchmark.py
```

# Inference on an NVIDIA A100

Measured, not estimated. Every number in this document came from the box named
below and nothing here is projected from anywhere else.

## Hardware and versions

| | |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB, compute capability 8.0 |
| Driver | 570.195.03 |
| TensorRT | 10.8.0.43 |
| PyTorch | 2.8.0+cu128, CUDA build 12.8 |
| Host | RunPod Secure Cloud, measured 2026-08-28T04:57:36Z |
| Model | MiniVLA, frozen ResNet-18, 11,450,884 parameters |
| ONNX | opset 17, 45.80 MB |

This is a **rented cloud GPU** number. It must never be blended with the Apple
Silicon CPU figures elsewhere in this repository.

**The card was shared.** Two other processes held memory on it for the whole
run, holding 932 MiB, 938 MiB at the start and 932 MiB, 1224 MiB at the end. Median latency is stable under
that, but the tail is not, so **p99 is reported and then discarded**. Every p99
in the sweep landed between 88 and 100 ms regardless of backend, including for a
kernel with a 0.4 ms median, which is a co-tenancy artifact and not a property
of any runtime here. Quote p50. Re-measure the tail on an idle card.

## Control loop latency at batch 1

For a robot this is the number that matters. It is the control period, and it is
the configuration the engines were actually optimised for, since the profile was
built with an opt batch of 1.

| Runtime | p50 latency | Speedup vs PyTorch | Max action error | Engine on disk |
|---|---|---|---|---|
| PyTorch eager FP32 | 2.415 ms | 1.00x | 0.000e+00 | n/a |
| PyTorch eager FP16 autocast | 2.986 ms | 0.81x | 5.079e-04 | n/a |
| TensorRT FP32 | 0.697 ms | 3.47x | 3.168e-03 | 47.08 MB |
| TensorRT FP16 | 0.516 ms | 4.68x | 7.344e-03 | 24.29 MB |
| TensorRT INT8 | 0.415 ms | 5.82x | 1.214e-01 | 13.80 MB |
| ONNX Runtime, CPU fallback | 599.6 ms | 0.004x | 6.137e-04 | n/a |

**TensorRT FP16 gives a 4.7x lower control loop latency than PyTorch eager.**
FP32 alone gives 3.5x, so most of the win is the graph and the kernel selection
rather than the precision.

**PyTorch FP16 autocast is slower than PyTorch FP32 at batch 1.** At this size
the per operator cast overhead costs more than the reduced precision saves. The
crossover is between batch 16 and batch 64, where autocast finally wins.

**The ONNX Runtime CUDA lane does not exist on this image.** The provider needs
CUDA 13 and libcublasLt.so.13 while the driver here is CUDA 12.8, so the session
fell back to the CPU. That row is a CPU number on a datacentre host CPU and it
is not comparable to the GPU rows. It is kept because deleting an inconvenient
lane is how comparison tables start lying.

## Throughput across batch size

| Batch | PyTorch eager FP32 | PyTorch eager FP16 autocast | TensorRT FP32 | TensorRT FP16 | TensorRT INT8 |
|---|---|---|---|---|---|
| 1 | 43 | 39 | 131 | 231 | 270 |
| 4 | 185 | 129 | 572 | 573 | 994 |
| 16 | 579 | 552 | 558 | 631 | 2517 |
| 64 | 1223 | 1574 | 1214 | 1959 | 3996 |

Units are inferences per second.

## The optimisation profile dominates the large batch numbers

| Batch | TensorRT FP32 p50 | PyTorch FP32 p50 |
|---|---|---|
| 1 | 0.697 ms | 2.415 ms |
| 4 | 0.929 ms | 2.400 ms |
| 16 | 4.362 ms | 2.536 ms |
| 64 | 89.638 ms | 7.544 ms |

TensorRT FP32 goes from 3.5x faster than PyTorch at batch 1 to **twelve times
slower at batch 64**. The engines were built with a profile of min 1, opt 1,
max 64. TensorRT picks kernels and tiling for the opt shape, so a batch 64
request runs on kernels chosen for a single sample. This is not a TensorRT
weakness, it is the profile being wrong for the workload, and it is worth
stating because a benchmark that quietly reported only the batch 1 row would
have looked better and taught less. An engine per opt batch, or an opt batch
matched to the serving size, is the fix. It has not been rebuilt and measured
here, so no improved number is claimed.

## Accuracy against PyTorch FP32

The action vector is three Cartesian deltas bounded to plus or minus 0.05 metres
and one gripper probability in zero to one. An error has to be read against that
range, not against zero.

| Batch | Runtime | Max abs error | Mean abs error | Max error as share of the delta range |
|---|---|---|---|---|
| 1 | TensorRT FP32 | 3.168e-03 | 8.129e-04 | 3.2% |
| 1 | TensorRT FP16 | 7.344e-03 | 1.905e-03 | 7.3% |
| 1 | TensorRT INT8 | 1.214e-01 | 4.195e-02 | 121.4% |
| 16 | TensorRT FP32 | 9.675e-03 | 5.363e-04 | 9.7% |
| 16 | TensorRT FP16 | 1.617e-02 | 1.186e-03 | 16.2% |
| 16 | TensorRT INT8 | 8.106e-01 | 5.627e-02 | 810.6% |
| 64 | TensorRT FP32 | 1.003e-02 | 5.383e-04 | 10.0% |
| 64 | TensorRT FP16 | 2.855e-02 | 1.134e-03 | 28.6% |
| 64 | TensorRT INT8 | 9.175e-01 | 6.530e-02 | 917.5% |

**INT8 is not usable for this model and that is the most useful result here.**
At batch 1 the worst case action error is 1.2e-01, which is larger than the
entire 0.10 metre width of the delta range, and it grows to 9.2e-01 at batch 64.
A controller handed that action does not do the task. INT8 is 1.7x faster than
FP16 and the speed is real, but the output is wrong, so the speed is worthless.

The builder log says why. Post training calibration inserts scales for the
convolutional path, and TensorRT then reported missing scale and zero point for
the tensors on the language branch, the embedding gather, the padding mask
comparison and the broadcast, and fell those layers back to higher precision.
A network that is a vision trunk plus a small token embedding path is not a
uniform quantisation target, and calibrating it as if it were is what produces
this. Quantisation aware training, or an explicit Q and DQ graph that leaves the
language branch alone, is the direction. Neither has been measured.

**FP16 is the honest recommendation.** 4.7x faster than eager at batch 1 for a
worst case action error of 7.3e-03, which is 7 percent of the delta range and
small next to the policy's own error.

## Engine build cost

| Precision | Build time | Engine size |
|---|---|---|
| FP32 | 221.0 s | 47.08 MB |
| FP16 | 489.2 s | 24.29 MB |
| INT8 | 851.9 s | 13.80 MB |

Build time is a one time deploy cost and is kept out of every latency table.
INT8 is the slowest to build and the least useful of the three here.

## Reproducing this

```bash
python3 scripts/fetch_weights.py
python3 scripts/export_onnx.py --checkpoint checkpoints/best_resnet18.pt \
  --output checkpoints/minivla_rn18.onnx
python3 scripts/build_trt_engines.py --onnx checkpoints/minivla_rn18.onnx \
  --precisions fp32 fp16 int8 --min-batch 1 --opt-batch 1 --max-batch 64
python3 scripts/bench_a100.py --batch-sizes 1 4 16 64 --output results/a100
```

The INT8 calibration cache is committed at `results/a100/minivla_int8.cache` so
an INT8 build is reproducible rather than re-derived from a fresh random slice.

### Two environment notes that cost real time

**TensorRT 11 cannot build these engines at all.** The pod shipped
`tensorrt_cu13` 11.2.1.2, which is a CUDA 13 build, and the driver is CUDA 12.8,
so every builder call failed with cudaError 35. Installing the CUDA 12 build
fixed the driver mismatch and then exposed a second problem. TensorRT 11 has
removed `BuilderFlag.FP16` and `BuilderFlag.INT8` entirely, leaving TF32 as the
only precision flag, and `NetworkDefinitionCreationFlag` is down to
`STRONGLY_TYPED`. Precision in TensorRT 11 comes from the ONNX graph, not from
builder flags, and the implicit calibrator path this repository uses does not
exist there. The engines were therefore built with **TensorRT 10.8.0.43**, which
is the version already pinned in `docker/Dockerfile.tensorrt`.


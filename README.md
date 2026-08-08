# MiniVLA

**A small vision language action model for robotic manipulation, measured honestly.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![TensorRT](https://img.shields.io/badge/TensorRT-10.8-76b900)
![Tests](https://img.shields.io/badge/tests-46%20passing-brightgreen)

MiniVLA takes a tabletop camera image and a natural language instruction, then predicts robot end effector actions for pick, push, and stack tasks. It implements the full VLA loop end to end. PyBullet simulation, scripted data collection, a frozen ResNet-18 vision tower, a learned language encoder, multimodal fusion, a compact action decoder, closed loop evaluation, and a production inference lane that exports to ONNX and builds TensorRT engines.

The model is deliberately small, 274,372 trainable parameters out of 11,450,884 total, so the whole pipeline runs on a laptop. The point is architectural understanding and measurement discipline rather than scale.

![Rollout](videos/demo_rollout.gif)

## What is worth looking at

**The evaluation is adversarial toward itself.** An earlier version of this project reported 80.0% success on pickup. That number was wrong for three separate reasons, all of them found and fixed here, and the honest number is 5.6%. The [postmortem](#what-an-earlier-version-of-this-table-got-wrong) is the part of this repository worth reading first.

**Every success rate ships with a floor and a ceiling.** Random weights, a constant action, and an instruction only policy that never sees the image establish the floor. The scripted expert establishes the ceiling. A bare percentage without those brackets is not interpretable.

**The metric that matters is named and defended.** For a manipulation policy that is single frame control loop latency at batch size one, not batched encoder throughput. Both are measured. Only one is called the headline.

**Negative results are reported.** A spatial softmax readout improved the visual representation a great deal by a linear probe and produced no closed loop gain at all. TensorRT int8 is the fastest lane and is unusable. Both are written up rather than dropped.

## Quick start

```bash
pip install -r requirements.txt
python scripts/demo.py
```

That collects a small dataset, trains briefly, evaluates, and writes a rollout GIF to `videos/`. PyBullet is used when installed. A deterministic kinematic fallback keeps the demo runnable where PyBullet wheels are not available.

The full pipeline:

```bash
python scripts/fetch_weights.py                       # cache ResNet-18 weights, see note below
python scripts/collect_demos.py --num-demos 5000 --save-dir data/demos --action-noise 0.01
python scripts/train.py --data-dir data/demos --epochs 50 --batch-size 128
python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100 --save-gifs
```

`fetch_weights.py` matters. The vision encoder falls back to a small hand written feature extractor when the torchvision weights are not already cached, and it used to do so silently. Every artifact produced before that script existed came from the fallback path. Run it once so the advertised architecture is the one that actually trains.

## Repository layout

```text
src/
  env/         PyBullet tabletop environment and the three task definitions
  data/        Scripted collection, dataset, augmentation
  model/       Vision tower, language encoder, fusion, action head, full VLA
  train/       Trainer, loss, config, frozen feature cache
  eval/        Closed loop rollout, bracketing baselines, visualisation
  inference/   ONNX export, TensorRT engines, int8 calibration, benchmark, report
scripts/       Entry points for every stage above
docs/          MODEL_QUALITY.md and INFERENCE_A100.md, the two long form writeups
docker/        Dockerfile.tensorrt, the pinned TensorRT 10.8 build environment
deploy/runpod/ Bootstrap and sync scripts for the rented A100 runs
tests/         46 tests, including a regression suite named after the bugs it guards
```

## Architecture

```text
Image 3x128x128                     Instruction tokens
      |                                     |
Vision encoder (ResNet-18, frozen)   Language encoder (learned embeddings)
      |                                     |
 512 dim feature                       128 dim feature
      |                                     |
      +------------- concat ----------------+
                       |
                  Fusion MLP
                       |
                  Action head
                       |
             dx, dy, dz, gripper
```

The vision encoder maps RGB observations to a 512 dimensional feature. The language encoder uses a small task vocabulary with learned embeddings and mean pooling, with no external language model dependency. The fusion module combines both streams with a two layer MLP. The action head predicts three Cartesian deltas bounded to plus or minus 0.05 metres and one gripper command.

Because the vision tower is frozen, its output for a given frame never changes across epochs. `src/train/cache.py` precomputes those features once and `VLAModel.forward_features` trains through them, which is numerically identical and roughly two orders of magnitude faster. The cache is opt in and refuses to engage when image augmentation is active, since augmentation breaks the assumption it rests on.

### The loss is not a plain MSE

The action vector mixes two quantities on completely different scales. The three deltas have a variance around 5e-4. The binary gripper command has a variance around 0.24. A plain MSE over all four entries puts roughly 99 percent of the gradient on the gripper bit, the delta head receives almost no signal, early stopping selects on gripper entropy alone, and the policy emits a near constant action. `src/train/losses.py` normalises the delta term per dimension and weights the gripper term explicitly.

## Results

Measured on 60 held out episodes, evaluation seed 20260827 against collection seed 42, frozen ResNet-18, Apple M3 Pro. Intervals are Wilson score intervals at 95 percent.

| Task | Success rate | 95% CI | Avg steps | Episodes |
|------|--------------|--------|-----------|----------|
| pickup | 5.6% | 1.0 to 25.8 | 31.0 | 18 |
| push | **62.5%** | 38.6 to 81.5 | 21.6 | 16 |
| stack | 0.0% | 0.0 to 12.9 | not available | 26 |
| **Overall** | **18.3%** | 10.6 to 29.9 | 22.5 | 60 |

Average steps is over successful episodes only. A task with no successes has no average, and it prints as not available rather than as 0.0, which a reader would misread as instant completion.

### Baselines that bracket the number

A success rate means nothing without a floor and a ceiling, so every run reports both on the same scenes.

| Policy | pickup | push | stack | Overall |
|--------|--------|------|-------|---------|
| Random weights | 0.0% | 0.0% | 0.0% | 0.0% |
| Constant action | 0.0% | 0.0% | 0.0% | 0.0% |
| Instruction only, image discarded | 0.0% | 50.0% | 0.0% | 13.3% |
| **MiniVLA** | **5.6%** | **62.5%** | **0.0%** | **18.3%** |
| Scripted expert | 100.0% | 100.0% | 100.0% | 100.0% |

The instruction only row is the important one. Half of push success is available to a policy that never looks at the image, because push has a dominant direction that the instruction alone reveals. MiniVLA beats that row, so it is using vision, but the honest read is that a good part of the push number was never a vision result at all.

### What an earlier version of this table got wrong

An earlier version reported 80.0% on pickup and 26.7% overall. Those numbers were wrong in three ways worth naming.

**Evaluation reused the collection seed.** 59 of 60 episodes replayed a scene the policy had trained on. The evaluation was a memorisation check wearing the clothes of a generalisation test.

**The grasp had no spatial requirement.** The success check attached the target block from anywhere within 0.25 metres, in a workspace 0.44 metres wide. That condition is satisfied everywhere on the table, so pickup success meant the gripper closed at all, not that the policy had found the block. The same branch also read the target colour straight off the task object, handing the policy the answer.

**The success threshold was lower than the one the code documented.** Without PyBullet the bar was a height of 0.065 with a grasp. With PyBullet it was the documented lift height of 0.11 with no grasp required. The published rate was measured against an easier and undocumented criterion than the one in the source.

All three are fixed. One rule now applies in both modes and it is the documented one. `docs/MODEL_QUALITY.md` records the full ablation.

### What actually moved the number

The single change that moved closed loop success was noise injected demonstrations, the DART style fix for covariate shift, which took overall success from 8.3% to 18.3%. A policy trained only on the expert's own trajectory sees nothing but states the expert visits, so its first small error moves it somewhere it has no data for and the errors compound. Executing a perturbed action while recording the expert's response to the state actually reached teaches recovery instead.

A spatial softmax readout measurably improved the representation, taking a linear probe on the gripper to block offset from R squared 0.66 to 0.91 on the same backbone and the same frames, and produced no closed loop gain at all. Better single step prediction is a poor proxy for closed loop success. That is a negative result and it is reported as one.

Two further defects are worth naming because they were silent. The horizontal flip augmentation was not label preserving. It negated the x delta correctly, but roughly a quarter of demonstrations carry the instruction push the block to the right, and a flipped frame shows a push to the left while the text still says right. The scene is left to right symmetric, so the model saw two identical looking inputs with the same instruction and opposite labels, whose Bayes optimal x delta is zero. The flip now rewrites the direction word too. Separately, the gripper marker was drawn filled, last, and up to nine pixels across, while a block is four, so a carried block was completely hidden behind it. Grasped and not grasped produced byte identical frames, which makes grasp state unobservable from a single image and the stack release action impossible to learn. The marker is now an outline.

## Inference optimization

The trained policy exports to a single self contained ONNX file with a dynamic batch axis, that file builds into TensorRT engines at fp32, fp16, and int8, and one benchmark sweeps runtime by precision by batch size.

```bash
python scripts/export_onnx.py --checkpoint checkpoints/best.pt
python scripts/build_trt_engines.py --onnx checkpoints/minivla.onnx
python scripts/run_inference_benchmark.py
```

The export writes `checkpoints/minivla.onnx`, engines land in `checkpoints/trt/`, and the benchmark writes JSON, markdown, and charts to `results/inference/`.

### The headline metric is control loop latency

For a manipulation policy the number that matters is how long the full observation to action path takes at batch size one. That path covers image preprocessing, vision encoding, language encoding, fusion, action decoding, and action postprocessing. Batched encoder throughput is reported separately and labelled the offline number, because a robot never sees it.

**A100-SXM4-80GB, driver 570.195.03, TensorRT 10.8.0.43, torch 2.8.0+cu128, batch 1, frozen ResNet-18, engines built with an opt batch of 1.**

| Runtime | Precision | p50 ms | Speedup vs eager | Max action error | Engine |
|---------|-----------|--------|------------------|------------------|--------|
| PyTorch eager CUDA | fp32 | 2.415 | 1.00x | reference | not applicable |
| PyTorch eager CUDA | fp16 autocast | 2.986 | 0.81x | 5.1e-04 | not applicable |
| TensorRT CUDA | fp32 | 0.697 | 3.47x | 3.2e-03 | 47.08 MB |
| **TensorRT CUDA** | **fp16** | **0.516** | **4.68x** | **7.3e-03** | **24.29 MB** |
| TensorRT CUDA | int8 | 0.415 | 5.82x | 1.2e-01 | 13.80 MB |
| ONNX Runtime CUDA EP | fp32 | not available | not available | not available | not applicable |

**fp16 is the recommendation.** It is 4.68x faster than eager with an action error four orders of magnitude below the action range.

p99 is deliberately omitted. Two other processes held memory on the card for the whole run and every p99 landed between 88 and 100 ms regardless of backend, including for a kernel with a 0.4 ms median. That is a co-tenancy artifact, not a property of a runtime, so the tail needs an idle card before it is quoted.

### int8 is fast and unusable

The action vector is three deltas bounded to plus or minus 0.05 metres. The worst case int8 error of 1.2e-01 is larger than that entire 0.10 metre range, and it reaches 9.2e-01 at batch 64. TensorRT reported missing scale and zero point across the language branch, the embedding gather, and the padding mask comparison, and fell those layers back. A vision trunk bolted to a token embedding path is not the uniform quantisation target that post training calibration assumes.

The int8 path still feeds a `trt.IInt8EntropyCalibrator2` from the same held out split the trainer keeps away from fitting, and writes a calibration cache so a rebuild reproduces the same engine. Build time is reported separately from inference time.

| Precision | Build seconds | Engine MB | Calibration |
|-----------|---------------|-----------|-------------|
| fp32 | 221.0 | 44.90 | none needed |
| fp16 | 489.2 | 23.17 | none needed |
| int8 | 851.9 | 13.16 | entropy calibrator, 139 held out frames in batches of 8 |

### CPU lanes

**These are a different network from the GPU table above and the two must not be read against each other.** The CPU rows are the 342,852 parameter fallback encoder, measured before the ResNet-18 tower actually loaded. Apple M3 Pro CPU, 500 timed iterations per lane after 50 warmup.

| Runtime | Precision | p50 ms | p99 ms | Control rate Hz | Action MAD vs fp32 |
|---------|-----------|--------|--------|-----------------|--------------------|
| PyTorch eager CPU | fp32 | 1.133 | 4.057 | 883 | reference |
| ONNX Runtime CPU EP | fp32 | 0.742 | 1.950 | 1348 | 3.3e-07 |
| OpenVINO CPU | fp32 | 1.063 | 2.605 | 941 | 1.6e-07 |

Splitting the fastest CPU lane by stage shows where the time goes. Preprocessing costs 0.061 ms, the model itself costs 0.644 ms, postprocessing costs 0.005 ms. The model dominates, so a faster runtime moves the control rate directly.

Batched throughput in samples per second, the offline number:

| Runtime | batch 1 | batch 8 | batch 32 |
|---------|---------|---------|----------|
| PyTorch eager CPU | 990 | 1019 | 1429 |
| ONNX Runtime CPU EP | 1553 | 3369 | 4945 |
| OpenVINO CPU | 1012 | 1776 | 2185 |

PyTorch eager barely gains from batching while ONNX Runtime scales well, which is the usual gap between per call eager dispatch and a fused graph.

### What has not been measured

Three things are unmeasured and are not claimed anywhere.

**Task success through a TensorRT engine.** Closed loop rollouts were run against PyTorch only, so no success delta is claimed for any GPU lane. Action error is the honest proxy, and for int8 it is already disqualifying.

**Tail latency on the GPU**, for the co-tenancy reason above.

**An engine with a profile matched to a large serving batch.** The engines here use an opt batch of 1, which is right for a control loop and wrong for throughput. The batch 64 numbers show the cost of that rather than a tuned result.

### Two environment findings worth recording

**TensorRT 11 cannot build these engines.** The 11.x line ships as a CUDA 13 build, and against a CUDA 12.8 driver every builder call fails with cudaError 35. Installing the CUDA 12 build clears that and exposes the real blocker, which is that TensorRT 11 has removed `BuilderFlag.FP16` and `BuilderFlag.INT8` entirely, leaving TF32 as the only precision flag, and reduced `NetworkDefinitionCreationFlag` to `STRONGLY_TYPED`. Precision there comes from the ONNX graph and the implicit calibrator path does not exist. These engines are built with TensorRT 10.8.0.43, pinned in `docker/Dockerfile.tensorrt`.

**The stock onnxruntime-gpu wheel does not match this driver.** Its CUDA provider wants CUDA 13 and libcublasLt.so.13, so on a CUDA 12.8 host it fails to load and the session silently falls back to the CPU. A benchmark that does not check `session.get_providers()` after construction will publish a CPU number under a CUDA label. This one checks.

To reproduce the GPU lanes:

```bash
docker run --gpus all -it --rm -v $PWD:/workspace -w /workspace \
  nvcr.io/nvidia/tensorrt:25.01-py3 bash
pip install -r requirements.txt onnxruntime-gpu nvidia-ml-py
python scripts/export_onnx.py --checkpoint checkpoints/best.pt
python scripts/build_trt_engines.py --onnx checkpoints/minivla.onnx
python scripts/run_inference_benchmark.py
```

GPU timings synchronize the stream before the clock is read, so they are real elapsed times rather than async queue artifacts. Peak memory and power draw come from NVML when present and report as not available when not.

Full detail on both lanes lives in [`docs/INFERENCE_A100.md`](docs/INFERENCE_A100.md) and [`docs/MODEL_QUALITY.md`](docs/MODEL_QUALITY.md).

## Testing

```bash
python -m pytest
```

46 tests covering the environment, dataset, model shapes, and the inference lane. `tests/test_regressions.py` is a suite named after the specific defects that shipped once, including the flip label inversion, the vocabulary leak from the validation split, the 0 to 255 image clamp, and the grasp radius. Each test names the failure it guards, because a test that passes whatever the code does reports coverage it does not have.

## Limitations

MiniVLA is a simulation project on simple tabletop tasks. Stack success is 0.0% and the confidence interval on pickup spans 1.0 to 25.8 percent, so pickup is better described as barely working than as working. Real world transfer would need depth sensing, calibrated control, stronger grasping, a larger and more diverse dataset, and hardware validation. The language system handles instruction templates rather than open vocabulary text.

---

Built by [Sanjith Shanmugavel](https://github.com/Sanjith-Shan).

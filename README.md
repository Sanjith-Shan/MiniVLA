# MiniVLA

Vision Language Action Model for Robotic Manipulation

MiniVLA is a lightweight multimodal model that takes a tabletop camera image and a natural language instruction, then predicts robot actions for pick, push, and stack tasks. It demonstrates the full VLA training loop with PyBullet simulation, scripted data collection, a frozen vision encoder, a learned language encoder, multimodal fusion, and a compact action decoder.

PyBullet is used when installed. A deterministic kinematic fallback keeps the quick demo runnable on machines where PyBullet wheels are not available.

## Demo

Run the quick pipeline to collect a small dataset, train briefly, evaluate, and save a rollout GIF.

```bash
pip install -r requirements.txt
python scripts/demo.py
```

GIF outputs are written to `videos/`.

## Architecture

```text
Image 3x128x128
  |
Vision encoder
  |
512 dim feature
  |
  +---- concat ---- Fusion MLP ---- Action head ---- dx dy dz gripper
  |
128 dim feature
  |
Language encoder
  |
Instruction tokens
```

The default model freezes the ResNet based vision tower and trains only the language, fusion, and action modules. A small CNN fallback keeps tests and local demos usable when torchvision weights are not available.

## Results

Quick demo result from the fallback simulator.

| Task | Success Rate | Avg Steps | Episodes |
|------|--------------|-----------|----------|
| pickup | 80.0% | 13.6 | 20 |
| push | 0.0% | 0.0 | 15 |
| stack | 0.0% | 0.0 | 25 |
| Overall | 26.7% | 13.6 | 60 |

The default fallback model reports 342,852 trainable parameters. With cached torchvision ResNet weights, the ResNet path freezes the vision tower by default and trains the lightweight language, fusion, and action modules.

## Quick Start

```bash
pip install -r requirements.txt
python scripts/demo.py
python scripts/collect_demos.py --num-demos 5000 --save-dir data/demos
python scripts/train.py --data-dir data/demos --epochs 50 --batch-size 128
python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100 --save-gifs
```

## Model Architecture

The vision encoder maps RGB observations to a 512 dimensional feature. The language encoder uses a tiny task vocabulary with learned embeddings and mean pooling. The fusion module combines both streams with a two layer MLP. The action head predicts three bounded Cartesian deltas and one gripper command.

This design keeps the trainable parameter count small while still showing the core VLA pattern used by larger robotics models.

## Data Collection

Data is collected with waypoint policies in simulation. Each successful episode is saved as one trajectory file with images, one instruction, actions, and a success flag. Failed trajectories are filtered so imitation learning trains on clean demonstrations.

## Limitations

MiniVLA is a simulation project for simple tabletop tasks. Real world transfer would need depth sensing, calibrated control, stronger grasping, larger and more diverse datasets, and hardware validation. The language system is limited to instruction templates.

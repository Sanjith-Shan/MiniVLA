import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.inference.benchmark import DEFAULT_BATCH_SIZES, run_sweep
from src.inference.report import render_markdown, save_charts
from src.inference.trt_engine import DEFAULT_ENGINE_DIR

DEFAULT_OUTPUT_DIR = "results/inference"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep runtime by precision by batch size for MiniVLA inference"
    )
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--onnx", default="checkpoints/minivla.onnx")
    parser.add_argument("--engine-dir", default=str(DEFAULT_ENGINE_DIR))
    parser.add_argument("--demo-dir", default="data/demos_demo_v2")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(DEFAULT_BATCH_SIZES))
    parser.add_argument("--latency-iterations", type=int, default=300)
    parser.add_argument("--latency-warmup", type=int, default=30)
    parser.add_argument("--throughput-iterations", type=int, default=30)
    parser.add_argument("--stage-iterations", type=int, default=100)
    parser.add_argument("--accuracy-samples", type=int, default=128)
    parser.add_argument("--latency-samples", type=int, default=32)
    parser.add_argument("--rollout-episodes", type=int, default=30)
    parser.add_argument("--rollout-max-steps", type=int, default=50)
    parser.add_argument("--skip-rollouts", action="store_true")
    parser.add_argument("--skip-charts", action="store_true")
    return parser.parse_args()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def main() -> int:
    args = parse_args()

    if not Path(args.onnx).exists():
        print(f"no onnx file at {args.onnx}. run scripts/export_onnx.py first")
        return 1

    results = run_sweep(
        onnx_path=args.onnx,
        checkpoint_path=args.checkpoint,
        demo_dir=args.demo_dir,
        engine_dir=args.engine_dir,
        batch_sizes=tuple(args.batch_sizes),
        latency_iterations=args.latency_iterations,
        latency_warmup=args.latency_warmup,
        throughput_iterations=args.throughput_iterations,
        stage_iterations=args.stage_iterations,
        accuracy_samples=args.accuracy_samples,
        latency_samples=args.latency_samples,
        rollout_episodes=0 if args.skip_rollouts else args.rollout_episodes,
        rollout_max_steps=args.rollout_max_steps,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    charts = [] if args.skip_charts else save_charts(results, output_dir)
    results["charts"] = charts

    json_path = output_dir / "inference_benchmark.json"
    json_path.write_text(json.dumps(results, indent=2, default=_json_default), encoding="utf-8")

    markdown_path = output_dir / "inference_benchmark.md"
    markdown_path.write_text(render_markdown(results), encoding="utf-8")

    measured = [entry for entry in results["lanes"] if entry["status"] == "measured"]
    skipped = [entry for entry in results["lanes"] if entry["status"] != "measured"]

    print("")
    print(f"hardware {results['provenance']['cpu_hardware_label']}")
    print(f"vision backbone {results['model']['vision_backbone']}")
    print("")
    print("control loop latency at batch size one")
    for entry in measured:
        loop = entry["control_loop"]
        print(
            f"  {entry['display']:22s} {entry['precision']:5s} p50 {loop['p50_ms']:7.3f} ms  "
            f"p99 {loop['p99_ms']:7.3f} ms  {loop['control_rate_hz']:8.1f} Hz  "
            f"on {entry['hardware']}"
        )
    for entry in skipped:
        print(
            f"  {entry['display']:22s} {entry['precision']:5s} not yet run. {entry['skip_reason']}"
        )

    print("")
    print(f"json written to {json_path}")
    print(f"markdown written to {markdown_path}")
    for chart in charts:
        print(f"chart written to {chart}")
    if skipped:
        print("")
        print(
            f"{len(skipped)} of {len(results['lanes'])} lanes did not run on this machine. "
            "Those rows say not yet run and no number was estimated for them."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

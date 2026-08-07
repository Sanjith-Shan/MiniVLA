import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import availability
from src.inference.trt_engine import (
    DEFAULT_ENGINE_DIR,
    PRECISIONS,
    EngineBuildError,
    build_engine,
    missing_tensorrt_message,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Build TensorRT engines for MiniVLA")
    parser.add_argument("--onnx", default="checkpoints/minivla.onnx")
    parser.add_argument("--engine-dir", default=str(DEFAULT_ENGINE_DIR))
    parser.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=list(PRECISIONS))
    parser.add_argument("--demo-dir", default="data/demos_demo_v2")
    parser.add_argument("--min-batch", type=int, default=1)
    parser.add_argument("--opt-batch", type=int, default=1)
    parser.add_argument("--max-batch", type=int, default=64)
    parser.add_argument("--calibration-batch", type=int, default=8)
    parser.add_argument("--calibration-samples", type=int, default=512)
    parser.add_argument("--calibration-cache", default=None)
    parser.add_argument(
        "--rebuild-calibration",
        action="store_true",
        help="delete any existing calibration cache so the ranges are estimated again",
    )
    parser.add_argument("--workspace-gb", type=float, default=1.0)
    return parser.parse_args()


def _write_report(engine_dir: Path, payload: dict) -> None:
    engine_dir.mkdir(parents=True, exist_ok=True)
    path = engine_dir / "build_report.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"build report written to {path}")


def main() -> int:
    args = parse_args()
    engine_dir = Path(args.engine_dir)
    status = availability.tensorrt_status()

    if not status.available:
        print("TensorRT engine build was not attempted.")
        print(f"reason. {status.reason}")
        print("")
        print(missing_tensorrt_message(engine_dir))
        _write_report(
            engine_dir,
            {
                "builds": [],
                "reason": status.reason,
                "hardware": availability.hardware_label("cuda"),
                "provenance": availability.provenance_record(),
            },
        )
        return 0

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"no onnx file at {onnx_path}. run scripts/export_onnx.py first")
        return 1

    hardware = availability.hardware_label("cuda")
    print(f"building engines on {hardware} with TensorRT {status.version}")

    calibration_cache = (
        Path(args.calibration_cache)
        if args.calibration_cache
        else engine_dir / "minivla_int8.cache"
    )

    if args.rebuild_calibration and calibration_cache.exists():
        calibration_cache.unlink()
        print(f"removed the existing calibration cache at {calibration_cache}")
    elif calibration_cache.exists():
        print(
            f"reusing the calibration cache at {calibration_cache}. "
            "pass --rebuild-calibration to estimate the ranges again"
        )

    def calibrator_factory(input_dtypes):
        from src.inference.calibration import calibration_arrays, make_int8_calibrator

        images, tokens = calibration_arrays(args.demo_dir, max_samples=args.calibration_samples)
        print(
            f"int8 calibration uses {images.shape[0]} held out frames "
            f"in batches of {args.calibration_batch}"
        )
        print(f"network input dtypes {input_dtypes}")
        return make_int8_calibrator(
            images,
            tokens,
            batch_size=args.calibration_batch,
            cache_path=calibration_cache,
            input_dtypes=input_dtypes,
        )

    builds = []
    for precision in args.precisions:
        try:
            record = build_engine(
                onnx_path,
                precision=precision,
                engine_dir=engine_dir,
                min_batch=args.min_batch,
                opt_batch=args.opt_batch,
                max_batch=args.max_batch,
                workspace_bytes=int(args.workspace_gb * (1 << 30)),
                calibrator_factory=calibrator_factory if precision == "int8" else None,
                calibration_batch=args.calibration_batch,
            )
        except EngineBuildError as error:
            print(f"{precision} build failed. {error}")
            builds.append({"precision": precision, "error": str(error)})
            continue

        record["hardware"] = hardware
        builds.append(record)
        print(
            f"{precision} engine built in {record['build_seconds']:.1f} s, "
            f"{record['size_bytes'] / (1024 * 1024):.2f} MB at {record['engine_path']}"
        )
        for note in record.get("notes", []):
            print(f"  note. {note}")

    if calibration_cache.exists():
        print(f"int8 calibration cache at {calibration_cache}")

    _write_report(
        engine_dir,
        {
            "builds": builds,
            "hardware": hardware,
            "tensorrt_version": status.version,
            "calibration_cache": str(calibration_cache) if calibration_cache.exists() else None,
            "provenance": availability.provenance_record(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

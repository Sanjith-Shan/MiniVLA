import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.export import (
    DEFAULT_ONNX_PATH,
    DEFAULT_OPSET,
    check_onnx_graph,
    export_onnx,
    verify_onnx_export,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Export the MiniVLA policy to ONNX")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--output", default=str(DEFAULT_ONNX_PATH))
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    record = export_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        opset=args.opset,
    )
    print(f"exported {record['onnx_path']}")
    print(f"vision backbone {record['vision_backbone']}")
    print(f"parameters {record['total_parameters']}")
    print(f"file size {record['size_bytes'] / (1024 * 1024):.2f} MB at opset {record['opset']}")

    graph = check_onnx_graph(record["onnx_path"])
    print(f"graph nodes {graph['node_count']} with {graph['initializer_count']} weights inlined")
    for tensor in graph["inputs"] + graph["outputs"]:
        print(f"  {tensor['name']} {tensor['shape']}")

    if args.skip_verify:
        print("verification skipped by request")
        return 0

    verification = verify_onnx_export(
        record["onnx_path"],
        checkpoint_path=args.checkpoint,
        tolerance=args.tolerance,
    )
    for row in verification["per_batch"]:
        state = "ok" if row["within_tolerance"] else "over tolerance"
        print(f"  batch {row['batch_size']} max abs diff {row['max_abs_diff']:.3e} {state}")

    if not verification["passed"]:
        print("the exported graph does not reproduce the eager model within tolerance")
        return 1

    print(
        f"onnx matches eager pytorch within {verification['tolerance']:.0e}, "
        f"worst case {verification['max_abs_diff']:.3e}"
    )

    report_path = Path(record["onnx_path"]).with_suffix(".export.json")
    report_path.write_text(
        json.dumps({"export": record, "graph": graph, "verification": verification}, indent=2),
        encoding="utf-8",
    )
    print(f"export record written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

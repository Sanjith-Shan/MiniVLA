"""Inference optimization lanes for MiniVLA.

Nothing in this package imports tensorrt, onnxruntime, or openvino at import
time. Every backend is resolved lazily so the package stays importable on a
machine with no GPU and the benchmark reports a skipped lane instead of failing.
"""

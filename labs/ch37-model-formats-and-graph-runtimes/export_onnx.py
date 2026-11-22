"""Teaching helpers for Chapter 37: list ONNX operators, hash a graph, and refuse pickle loads.

A 135M export belongs to Lab 32c / a later Lab 37a, on the one-job queue.
This module is for small graphs and for file-level checks you can run anytime.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


class UntrustedPickle(RuntimeError):
    """Raised when a path looks like a pickle checkpoint and is not allowed."""


def refuse_pickle(path: Path) -> None:
    """Refuse a load if the file is a pickle, not safetensors or ONNX.

    This is a teaching guard, not a complete security scanner. Magic bytes:
    safetensors starts with an 8-byte header length; ONNX is a protobuf that
    often starts with 0x08; pickle often starts with 0x80 0x02 / 0x03 / 0x04.
    """
    data = Path(path).read_bytes()[:8]
    if data[:1] == b"\x80" and (len(data) > 1 and data[1] in b"\x02\x03\x04\x05"):
        raise UntrustedPickle(
            f"{path} looks like a pickle (protocol {data[1]}). "
            "Load a safetensors or ONNX file instead, or torch.load(..., weights_only=True) "
            "only on a file you already trust."
        )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def list_ops(path: Path) -> dict:
    """Op types, counts, and input/output names. Requires the `onnx` package."""
    import onnx
    model = onnx.load(str(path))
    counts: dict[str, int] = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return {
        "ir_version": model.ir_version,
        "opset": [d.version for d in model.opset_import],
        "producer": model.producer_name,
        "n_nodes": len(model.graph.node),
        "ops": dict(sorted(counts.items())),
        "inputs": [i.name for i in model.graph.input],
        "outputs": [o.name for o in model.graph.output],
        "sha256": file_sha256(path),
        "bytes": Path(path).stat().st_size,
    }


def coverage_gap(path: Path, supported: set[str]) -> dict:
    """Which op types in the graph are not in `supported`.

    `supported` is a set you pass in, for a named provider or a named tool,
    not a claim about every ONNX Runtime build.
    """
    info = list_ops(path)
    present = set(info["ops"])
    missing = sorted(present - supported)
    return {**info, "supported_spec": sorted(supported), "missing_ops": missing, "covered": not missing}

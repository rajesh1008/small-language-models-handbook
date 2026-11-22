"""Supply-chain refusals: pickle, latest pins, sha256."""
from __future__ import annotations

import hashlib
from pathlib import Path

PICKLE_SUFFIXES = {".pt", ".pth", ".bin", ".pkl", ".pickle"}
SAFE_SUFFIXES = {".safetensors", ".gguf", ".onnx"}


class SupplyError(ValueError):
    pass


def refuse_pickle(path) -> None:
    suffix = Path(path).suffix.lower()
    if suffix in PICKLE_SUFFIXES:
        raise SupplyError(f"refuse pickle load: {path}")


def refuse_latest(revision: str | None, repo: str | None = None) -> None:
    rev = (revision or "").strip().lower()
    if rev in {"", "latest", "main", "master"}:
        raise SupplyError(f"refuse floating revision {revision!r} for {repo or 'repo'}")


def check_sha256(path, expected: str) -> str:
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got.lower() != expected.lower():
        raise SupplyError(f"sha256 mismatch for {path}: expected {expected}, got {got}")
    return got

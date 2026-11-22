#!/usr/bin/env python3
"""Inspect a GGUF header without loading a runtime. Refuse pickle-looking files."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

GGML_TYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
}


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        if limit is None:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        else:
            h.update(f.read(limit))
    return h.hexdigest()


def looks_like_pickle(buf: bytes) -> bool:
    return len(buf) >= 2 and buf[0] == 0x80 and buf[1] in range(0x02, 0x06)


def _u32(f):
    b = f.read(4)
    if len(b) != 4:
        raise ValueError("truncated u32")
    return struct.unpack("<I", b)[0]


def _u64(f):
    b = f.read(8)
    if len(b) != 8:
        raise ValueError("truncated u64")
    return struct.unpack("<Q", b)[0]


def _s64(f):
    b = f.read(8)
    if len(b) != 8:
        raise ValueError("truncated s64")
    return struct.unpack("<q", b)[0]


def _str(f):
    n = _u64(f)
    if n > 10_000_000:
        raise ValueError(f"implausible string length {n}")
    b = f.read(n)
    if len(b) != n:
        raise ValueError("truncated string")
    return b.decode("utf-8", errors="replace")


def _skip_value(f, typ: int, depth=0):
    # GGUF value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool,
    # 8 string, 9 array, 10 u64, 11 i64, 12 f64
    if typ in (0, 1, 7):
        f.read(1)
    elif typ in (2, 3):
        f.read(2)
    elif typ in (4, 5, 6):
        f.read(4)
    elif typ in (10, 11, 12):
        f.read(8)
    elif typ == 8:
        _str(f)
    elif typ == 9:
        et = _u32(f)
        n = _u64(f)
        if n > 50_000_000:
            raise ValueError("implausible array")
        for _ in range(n):
            _skip_value(f, et, depth + 1)
    else:
        raise ValueError(f"unknown value type {typ}")


def _read_value(f, typ: int):
    if typ == 0:
        return int.from_bytes(f.read(1), "little")
    if typ == 1:
        return int.from_bytes(f.read(1), "little", signed=True)
    if typ == 2:
        return struct.unpack("<H", f.read(2))[0]
    if typ == 3:
        return struct.unpack("<h", f.read(2))[0]
    if typ == 4:
        return struct.unpack("<I", f.read(4))[0]
    if typ == 5:
        return struct.unpack("<i", f.read(4))[0]
    if typ == 6:
        return struct.unpack("<f", f.read(4))[0]
    if typ == 7:
        return bool(f.read(1)[0])
    if typ == 8:
        return _str(f)
    if typ in (10,):
        return struct.unpack("<Q", f.read(8))[0]
    if typ == 11:
        return struct.unpack("<q", f.read(8))[0]
    if typ == 12:
        return struct.unpack("<d", f.read(8))[0]
    if typ == 9:
        et = _u32(f)
        n = _u64(f)
        if n > 64 and et != 8:
            # skip huge numeric arrays; record length only
            for _ in range(n):
                _skip_value(f, et)
            return {"array_type": et, "n": n, "omitted": True}
        if n > 32 and et == 8:
            # keep a few strings
            vals = [_read_value(f, et) for _ in range(min(n, 8))]
            for _ in range(max(0, n - 8)):
                _skip_value(f, et)
            return {"array_type": et, "n": n, "head": vals}
        return [_read_value(f, et) for _ in range(n)]
    raise ValueError(f"unknown value type {typ}")


INTEREST = (
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "tokenizer.ggml.model",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
    "general.alignment",
)


def inspect(path: Path) -> dict:
    size = path.stat().st_size
    head = path.read_bytes()[:8]
    if looks_like_pickle(head):
        return {"path": str(path), "error": "looks_like_pickle", "refused": True, "size": size}
    if head[:4] != b"GGUF":
        return {
            "path": str(path),
            "error": "not_gguf_magic",
            "magic": head[:4].hex(),
            "refused": True,
            "size": size,
        }
    out: dict = {"path": str(path), "size": size, "sha256": sha256(path), "refused": False}
    with path.open("rb") as f:
        magic = f.read(4)
        version = _u32(f)
        n_tensors = _u64(f)
        n_kv = _u64(f)
        out.update({"magic": magic.decode("ascii"), "version": version, "n_tensors": n_tensors, "n_kv": n_kv})
        meta = {}
        keys = []
        for _ in range(n_kv):
            key = _str(f)
            typ = _u32(f)
            keys.append(key)
            if key in INTEREST or key.endswith(".context_length") or key.endswith(".block_count"):
                meta[key] = _read_value(f, typ)
            else:
                _skip_value(f, typ)
        types = {}
        names = []
        for i in range(n_tensors):
            name = _str(f)
            nd = _u32(f)
            dims = [_s64(f) for _ in range(nd)]
            typ = _u32(f)
            _off = _u64(f)
            tname = GGML_TYPE.get(typ, f"type_{typ}")
            types[tname] = types.get(tname, 0) + 1
            if i < 8 or tname in {"F16", "F32", "BF16"} and i < 12:
                names.append({"name": name, "shape": dims, "type": tname})
        out["metadata_keys_n"] = len(keys)
        out["metadata_of_interest"] = meta
        out["type_mix"] = types
        out["tensor_head"] = names
    out["floors"] = {
        "note": "135M reference floors, for comparison only if this file is that parent",
        "f16_weight_only_bytes": 269030016,
        "q4_weight_only_bytes": 67257504,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    path = Path(args.path)
    if not path.is_file():
        print(json.dumps({"error": "missing_file", "path": str(path)}))
        sys.exit(2)
    info = inspect(path)
    print(json.dumps(info, indent=2, default=str))
    sys.exit(0 if not info.get("error") else 1)


if __name__ == "__main__":
    main()

"""Lab 31a: compare grains on a named 135M tensor. Queued; do not invent numbers."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from sparrow.quant.granularity import compare

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "ch18-supervised-fine-tuning/runs/masked-model/model.safetensors"
DEFAULT_TENSOR = "model.layers.15.mlp.down_proj.weight"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tensor", default=DEFAULT_TENSOR)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results-31a.json"))
    args = ap.parse_args()
    from safetensors import safe_open
    with safe_open(str(args.model), framework="pt", device="cpu") as f:
        x = f.get_tensor(args.tensor).float()
    rows = {"tensor": args.tensor, "shape": list(x.shape), "min": float(x.min()), "max": float(x.max())}
    rows["symmetric"] = compare(x, block=args.block, symmetric=True)
    rows["asymmetric"] = compare(x, block=args.block, symmetric=False)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

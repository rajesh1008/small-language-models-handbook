"""Lab 30a: error_report on a named tensor of the Chapter 18 masked 135M extractor."""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.quant.affine import from_minmax, error_report

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "ch18-supervised-fine-tuning/runs/masked-model/model.safetensors"
DEFAULT_TENSOR = "model.layers.15.mlp.down_proj.weight"


def load_tensor(path: Path, name: str) -> torch.Tensor:
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        if name == "list":
            return f.keys()
        return f.get_tensor(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--tensor", default=DEFAULT_TENSOR)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results-30a.json"))
    ap.add_argument("--hist", type=Path, default=Path(__file__).with_name("fig-30-1-error-hist.png"))
    args = ap.parse_args()
    if args.list:
        from safetensors import safe_open
        with safe_open(str(args.model), framework="pt", device="cpu") as f:
            for k in f.keys():
                print(k, tuple(f.get_slice(k).get_shape()))
        return
    x = load_tensor(args.model, args.tensor).float()
    lo, hi = float(x.min()), float(x.max())
    rows = {"tensor": args.tensor, "shape": list(x.shape), "min": lo, "max": hi, "mean": float(x.mean()), "std": float(x.std()), "maps": {}}
    for name, symmetric in (("symmetric_int8", True), ("asymmetric_int8", False)):
        aff = from_minmax(lo, hi, symmetric=symmetric)
        r = error_report(x, aff)
        r.update({"scale": aff.scale, "zero": aff.zero, "qmin": aff.qmin, "qmax": aff.qmax})
        rows["maps"][name] = r
        print(name, r)
    # optional histogram of signed errors under both maps
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for name, symmetric, colour in (("symmetric", True, "#1f4e79"), ("asymmetric", False, "#c45911")):
            aff = from_minmax(lo, hi, symmetric=symmetric)
            err = (x - aff.dequantise(aff.quantise(x))).float().flatten().numpy()
            ax.hist(err, bins=80, histtype="step", color=colour, label=name, density=True)
        ax.set_xlabel("x − x̂")
        ax.set_ylabel("density")
        ax.set_title(args.tensor)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.hist, dpi=140)
        plt.close()
        rows["hist"] = str(args.hist)
    except Exception as e:
        rows["hist_error"] = type(e).__name__ + ": " + str(e)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

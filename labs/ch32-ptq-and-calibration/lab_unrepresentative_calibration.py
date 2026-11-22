"""Lab 32a (toy): a calm calibration set versus a wild production set.

Synthetic tensors only, unless --activations points at a saved .pt file of real
activations. Does not invent a Fieldnote complete-record rate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.quant.calibrate import absmax_range, percentile_range, mse_search_range, report_on, smooth_channels
from sparrow.quant.affine import error_report


def make_sets(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    # "calibration": calm, no wild tickets
    cal = torch.randn(2048, generator=g) * 0.05
    # "production": same generator family, plus a handful of wild values
    prod = torch.randn(2048, generator=g) * 0.05
    prod[-8:] = 2.5 * torch.randn(8, generator=g).sign()  # magnitude 2.5, mixed signs
    return cal, prod


def eval_rule(name, rng, cal, prod):
    return {
        "rule": name,
        "cal": report_on(cal, rng, symmetric=True),
        "prod": report_on(prod, rng, symmetric=True),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--activations", type=Path, default=None, help="optional .pt with cal/prod tensors")
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("results-32a-toy.json"))
    args = ap.parse_args()
    if args.activations and args.activations.exists():
        blob = torch.load(args.activations, map_location="cpu", weights_only=True)
        cal, prod = blob["cal"], blob["prod"]
        source = str(args.activations)
    else:
        cal, prod = make_sets(args.seed)
        source = f"synthetic_seed_{args.seed}"

    # ranges fitted on cal only
    r_abs = absmax_range(cal, symmetric=True)
    r_p99 = percentile_range(cal, 99.0, symmetric=True)
    r_p999 = percentile_range(cal, 99.9, symmetric=True)
    r_mse, mse_rows = mse_search_range(cal, symmetric=True)
    # oracle: absmax on production (not allowed in a real protocol; diagnostic only)
    r_oracle = absmax_range(prod, symmetric=True)
    # honest: absmax on cal+a few prod-like tails (8 wild values appended)
    mixed = torch.cat([cal, prod[-8:]])
    r_mixed = absmax_range(mixed, symmetric=True)

    report = {
        "source": source,
        "cal_absmax": float(cal.abs().max()),
        "prod_absmax": float(prod.abs().max()),
        "fitted_on_cal": {
            "absmax": eval_rule("absmax_cal", r_abs, cal, prod),
            "p99": eval_rule("p99_cal", r_p99, cal, prod),
            "p999": eval_rule("p999_cal", r_p999, cal, prod),
            "mse_search": eval_rule(r_mse.rule, r_mse, cal, prod),
        },
        "mse_search_rows_on_cal": mse_rows,
        "oracle_absmax_on_prod": eval_rule("absmax_prod_oracle", r_oracle, cal, prod),
        "absmax_cal_plus_eight_wild": eval_rule("absmax_mixed", r_mixed, cal, prod),
        "note": "toy unless --activations is a real file; not a Fieldnote quality row",
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("source", "cal_absmax", "prod_absmax")}, indent=2))
    for k, v in report["fitted_on_cal"].items():
        print(k, "cal_clip", v["cal"]["clip_frac"], "prod_clip", v["prod"]["clip_frac"],
              "cal_mse", v["cal"]["mse"], "prod_mse", v["prod"]["mse"])
    print("oracle prod_mse", report["oracle_absmax_on_prod"]["prod"]["mse"],
          "mixed prod_mse", report["absmax_cal_plus_eight_wild"]["prod"]["mse"])
    print("wrote", args.out)

    # SmoothQuant plant, same seed family
    g = torch.Generator().manual_seed(args.seed + 1)
    x = torch.randn(16, 32, generator=g) * 0.3
    w = torch.randn(24, 32, generator=g) * 0.05
    x[:, 0] *= 20  # loud activation channel
    xs, ws, s = smooth_channels(x, w, alpha=0.5)
    y = x @ w.T
    ys = xs @ ws.T
    from sparrow.quant.granularity import per_tensor
    # both-sides INT8 before and after, per-tensor absmax
    def both_mse(xa, wa, yref):
        qx, qw = per_tensor(xa, symmetric=True), per_tensor(wa, symmetric=True)
        return float(((qx.x_hat @ qw.x_hat.T) - yref).pow(2).mean())
    yref = y
    sq = {
        "float_product_max_abs_diff": float((y - ys).abs().max()),
        "mse_int8_before": both_mse(x, w, yref),
        "mse_int8_after": both_mse(xs, ws, yref),
        "s0": float(s[0]),
        "s_median": float(s.median()),
    }
    Path(str(args.out).replace(".json", "-smoothquant.json")).write_text(json.dumps(sq, indent=2) + "\n")
    print("smoothquant", sq)


if __name__ == "__main__":
    main()

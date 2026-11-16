"""Figure 24.3: complete-record rate and web bits per byte against LoRA rank, from results-lora.jsonl.

    python3 plots24.py sweep [--full 0.935] [--out ../../images/ch24-plot01.png]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sweep_series(rows):
    """Split rows into plain LoRA and rsLoRA series over rank (all targets, lora variant, not QLoRA)."""
    out = {"LoRA, alpha = 2r": [], "rsLoRA, alpha = r": []}
    for r in rows:
        if r["variant"] != "lora" or r["targets"] != "all" or r["qlora"]:
            continue
        out["rsLoRA, alpha = r" if r["rslora"] else "LoRA, alpha = 2r"].append((r["rank"], r["complete"], r["end"]["bpb_web"]))
    return {k: sorted(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweep"])
    ap.add_argument("--results", default=str(HERE / "results-lora.jsonl"))
    ap.add_argument("--full", type=float, default=0.935, help="Chapter 18 full fine-tune complete rate")
    ap.add_argument("--out", default=str(HERE.parents[1] / "images" / "ch24-plot01.png"))
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(l) for l in Path(a.results).read_text().splitlines() if l.strip()]
    series = sweep_series(rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6), dpi=300)
    for (label, pts), c in zip(series.items(), ("#1f77b4", "#d62728")):
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, label=label)
            ax2.plot([p[0] for p in pts], [p[2] for p in pts], "o-", color=c, label=label)
    ax1.axhline(a.full, color="#555", ls="--", label="full fine-tune (Chapter 18)")
    for ax, y in ((ax1, "complete-record rate (62 test items)"), (ax2, "held-out web bits per byte")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("LoRA rank")
        ax.set_ylabel(y)
        ax.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

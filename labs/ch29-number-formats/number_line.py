"""Figure 29.2: representable finite values of short formats, on a number line.

    python3 number_line.py --out fig-29-2-number-line.png
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from sparrow.quant.formats import representable  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "fig-29-2-number-line.png"))
    ap.add_argument("--formats", default="fp16,bf16,e4m3,e2m1")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [s.strip() for s in a.formats.split(",") if s.strip()]
    fig, axes = plt.subplots(len(names), 1, figsize=(9, 1.6 * len(names)), dpi=200, sharex=True)
    if len(names) == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        vals = sorted({v for v in representable(name) if math.isfinite(v)})
        # Plot on a symmetric linear axis around zero, clipped to a readable window.
        window = 8.0 if name in {"e2m1", "e4m3"} else 4.0
        shown = [v for v in vals if abs(v) <= window]
        ax.eventplot([shown], colors=["#1f4e79"], lineoffsets=0, linelengths=0.8)
        ax.set_yticks([])
        ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=28)
        ax.set_xlim(-window, window)
        ax.axvline(0, color="#888", lw=0.6)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(f"{name}: {len(vals)} finite values, {len(shown)} shown in ±{window:g}", fontsize=9, loc="left")
    axes[-1].set_xlabel("representable value")
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out, "formats", names)


if __name__ == "__main__":
    main()

"""Chapter 12, Figure 12.2: extraction quality against resident memory, with the Pareto front.

A model is on the front if no other model is both smaller in memory and at least as good. Error bars
are the 95% bootstrap intervals from bakeoff.py, which is the reminder that two dots whose bars overlap
have not been separated by this evaluation.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
S = json.loads((HERE / "bakeoff.json").read_text())
pts = sorted((v["resident_mb"] or 0, v["extract"], v["extract_lo"], v["extract_hi"], k) for k, v in S.items())
front, best = [], -1.0
for mem, q, *_rest, name in pts:
    if q > best:
        front.append((mem, q, name))
        best = q
markers = "osD^vP*Xh"
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for i, (mem, q, lo, hi, name) in enumerate(pts):
    on = any(n == name for *_m, n in front)
    ax.errorbar(mem, q, yerr=[[q - lo], [hi - q]], fmt=markers[i % len(markers)], ms=8, capsize=3,
                color="#1f5fa8" if on else "#c0504d", mec="black", label=f"{name}{' (front)' if on else ''}")
    ax.annotate(name, (mem, q), textcoords="offset points", xytext=(6, 6), fontsize=8)
ax.plot([m for m, _q, _n in front], [q for _m, q, _n in front], "--", color="#1f5fa8", lw=1.2)
ax.set_xlabel("Resident memory in Ollama at num_ctx 2048 (MB)")
ax.set_ylabel("Complete records, extract-v1 test split")
ax.set_ylim(-0.02, 1.02)
ax.grid(alpha=0.3)
ax.set_title("Fieldnote bake-off: quality against memory")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "fig-12-2-pareto.png")
print("front:", " -> ".join(f"{n} ({m:.0f} MB, {q:.2f})" for m, q, n in front))

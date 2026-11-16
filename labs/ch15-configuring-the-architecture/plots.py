"""Figure 15.2: held-out bits per byte against depth at about 1.2M non-embedding parameters (results-shape.jsonl)."""
import json
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).parent
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
rows = [json.loads(l) for l in (HERE / "results-shape.jsonl").read_text().splitlines()]
by = defaultdict(list)
for r in rows:
    by[(r["layers"], r["d_model"])].append(r["bits_per_byte"])
shapes = sorted(by)
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for (L, d) in shapes:
    v = by[(L, d)]
    ax.scatter([L] * len(v), v, color="#1f5fa8", s=70, zorder=3, marker="o")
xs = [L for L, _ in shapes]; ms = [sum(by[s]) / len(by[s]) for s in shapes]
ax.plot(xs, ms, "-", color="#b5321f", lw=2.4, label="mean of seeds")
for (L, d), m in zip(shapes, ms):
    ax.annotate(f"{L}×{d}", (L, m), xytext=(6, 8), textcoords="offset points", fontsize=11, color="#333333")
ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
ax.set_xlabel("layers (width shrinks to hold ~1.2M non-embedding parameters)")
ax.set_ylabel("held-out bits per byte after 600 steps")
ax.set_title("Loss against shape at a fixed parameter count")
ax.scatter([], [], color="#1f5fa8", s=70, label="one seed")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE / "fig-15-1-shape-sweep.png")
print("written")

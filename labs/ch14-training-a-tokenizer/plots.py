"""Figure 14.x: fertility by vocabulary size, from results-fertility.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common14 import HERE

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
rows = json.loads((HERE / "results-fertility.json").read_text())
own = [r for r in rows if r["name"].startswith("sparrow")]
refs = [r for r in rows if not r["name"].startswith("sparrow")]
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
styles = {"web": ("#1f5fa8", "-", "o", "held-out web"), "wiki": ("#0f7b6c", "--", "s", "HVAC and lift articles"),
          "notes": ("#b5321f", ":", "^", "work orders")}
for k, (c, ls, m, lab) in styles.items():
    ax.plot([r["vocab"] for r in own], [r[f"{k}_tpw"] for r in own], ls, color=c, marker=m, lw=2.5, ms=8,
            label=f"Sparrow BPE, {lab}")
    for r, mk in zip(refs, ("P", "X", "D")):
        ax.scatter(r["vocab"], r[f"{k}_tpw"], color=c, marker=mk, s=90, zorder=3)
for r, mk in zip(refs, ("P", "X", "D")):
    ax.scatter([], [], color="#444444", marker=mk, s=90, label=f"{r['name']} ({r['vocab']:,})")
ax.set_xscale("log", base=2)
ax.set_xlabel("vocabulary size (log scale)")
ax.set_ylabel("tokens per word on held-out text")
ax.set_title("Fertility falls with vocabulary size, then flattens")
ax.legend(frameon=False, fontsize=10.5, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(HERE / "fig-14-1-fertility.png")
print("written")

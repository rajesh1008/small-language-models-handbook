"""Figures for Chapter 13: the mixture ablation (from results-mixture.json) and LSH candidate curves."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE
from sparrow.data.dedup import candidate_probability

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
r = json.loads((HERE / "results-mixture.json").read_text())
x = [100 * d["domain_fraction"] for d in r]
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for key, label, c, ls, m in (("web", "held-out web text", "#1f5fa8", "-", "o"),
                             ("wiki_hvac", "HVAC and lift articles (never trained on)", "#0f7b6c", "--", "s"),
                             ("notes", "held-out work orders", "#b5321f", ":", "^")):
    ax.plot(x, [d[key] for d in r], ls, color=c, marker=m, lw=2.5, ms=9, label=label)
    ax.annotate(f"{r[-1][key]:.2f}", (x[-1], r[-1][key]), xytext=(8, 0), textcoords="offset points", va="center", color=c)
ax.set_xlabel("share of training rows drawn from work orders (%)")
ax.set_ylabel("loss (nats per byte)")
ax.set_title("Five byte-level Sparrows, same steps, different mixtures")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(HERE / "fig-13-1-mixture-ablation.png")

s = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for (b, rr), c, ls in (((16, 8), "#1f5fa8", "-"), ((32, 4), "#b5321f", "--"), ((8, 16), "#0f7b6c", ":")):
    ax.plot(s, [candidate_probability(v, b, rr) for v in s], ls, color=c, lw=2.5,
            label=f"{b} bands x {rr} rows (rises near {(1 / b) ** (1 / rr):.2f})")
ax.axvline(0.6875, color="#555555", lw=1)
ax.annotate("test pair, Jaccard 0.69", (0.6875, 0.05), xytext=(6, 0), textcoords="offset points", color="#333333")
ax.set_xlabel("Jaccard similarity of two documents")
ax.set_ylabel("probability they become LSH candidates")
ax.set_title("The same 128-value signature, banded three ways")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(HERE / "fig-13-2-lsh-curves.png")
print("written")

"""Plot results-power.txt as Figure 10.4: power against number of items, paired and unpaired."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
rows = [line.split() for line in (HERE / "results-power.txt").read_text().splitlines()
        if line.strip()[:1].isdigit() and len(line.split()) == 4]
n = [int(r[0]) for r in rows]
paired, unpaired = [float(r[1]) for r in rows], [float(r[2]) for r in rows]
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
ax.plot(n, paired, "o-", color="#1d4ed8", label="paired (sign test on disagreements)")
ax.plot(n, unpaired, "s--", color="#b45309", label="unpaired (two-proportion z-test)")
ax.axhline(0.8, color="#475569", lw=1, ls=":")
ax.text(n[0], 0.82, "80% power", color="#475569")
ax.set_xscale("log")
ax.set_xticks(n, [str(x) for x in n])
ax.set_ylim(0, 1.02)
ax.set_xlabel("evaluation items (log scale)")
ax.set_ylabel("chance of detecting B > A at alpha 0.05")
ax.set_title("Detecting a 3-point gain (0.90 to 0.93), systems disagree on 8% of items")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(HERE / "fig-10-4-power.png")
print("wrote fig-10-4-power.png")

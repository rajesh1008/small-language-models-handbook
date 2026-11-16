"""Chapter 21 figure: depth pruning and healing. Left: complete-record rate and web bits per byte for each model.
Right: training loss on the records during healing (cross-entropy term for the KD runs).
Reads results-prune.jsonl; writes fig-21-3-healing.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
rows = {}
for l in (HERE / "results-prune.jsonl").read_text().splitlines():
    r = json.loads(l); rows[r["run"]] = r                     # last row per run wins
ORDER = [("full-none", "30 blocks\n(unpruned)"), ("prune10-none", "20 blocks\nno healing"), ("prune10-sft", "20 blocks\nSFT heal"),
         ("prune10-kd", "20 blocks\nKD heal"), ("prune10-first-kd", "first 10 cut\nKD heal")]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 6), dpi=300)
xs = range(len(ORDER))
a.bar([x - 0.2 for x in xs], [rows[k]["complete"] for k, _ in ORDER], width=0.4, color="#2ca02c", label="complete records (62)")
a2 = a.twinx()
a2.bar([x + 0.2 for x in xs], [rows[k]["bpb_web"] for k, _ in ORDER], width=0.4, color="#9467bd", label="web bits per byte")
a.set_xticks(list(xs)); a.set_xticklabels([n for _, n in ORDER], fontsize=7)
a.set_ylabel("Complete-record rate"); a2.set_ylabel("Held-out web bits per byte")
a.set_ylim(0, 1); a.legend(loc="upper left", frameon=False, fontsize=8); a2.legend(loc="upper right", frameon=False, fontsize=8)
for run, label, c, key in (("prune10-sft", "SFT heal", "#1f77b4", "loss"), ("prune10-kd", "KD heal (CE term)", "#ff7f0e", "ce"),
                           ("prune10-first-kd", "first 10 cut, KD (CE term)", "#d62728", "ce")):
    log = rows[run]["log"]
    b.plot([r["step"] for r in log], [r[key] for r in log], marker="o", ms=3, color=c, label=label)
b.set_yscale("log"); b.set_xlabel("Healing step (batch 8)"); b.set_ylabel("Cross-entropy on the records (log scale)")
b.grid(alpha=0.3); b.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig-21-3-healing.png")
print("wrote fig-21-3-healing.png")

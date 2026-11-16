"""Chapter 19 figure: reward margin and chosen-reply log-probability over DPO training.
Left: mean margin (policy-minus-reference log-ratio difference) per logged step. Right: mean log-prob per token of
the chosen replies on 40 held-out pairs. Reads results-curve-RUN.json; writes fig-19-1-margins.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = [("dpo-mixed", "DPO, lr 5e-6 (recipe)", "#1f77b4"), ("dpo-hilr", "DPO, lr 5e-5 (Lab 19b)", "#d62728"),
        ("dpo-offtask", "DPO, off-task pairs only (Lab 19)", "#ff7f0e")]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=160)
for run, label, c in RUNS:
    p = HERE / f"results-curve-{run}.json"
    if not p.exists():
        continue
    rows = json.loads(p.read_text())
    tr = [r for r in rows if "margin" in r]
    a.plot([r["step"] for r in tr], [r["margin"] for r in tr], color=c, label=label)
    ev = [r for r in rows if "val_logp_chosen" in r]
    b.plot([r["step"] for r in ev], [r["val_logp_chosen"] for r in ev], color=c, marker="o", label=label)
    b.plot([r["step"] for r in ev], [r["val_logp_rejected"] for r in ev], color=c, marker="x", ls=":")
a.set_xlabel("Step (8 pairs)"); a.set_ylabel("Margin, nats (training batch)"); a.set_title("Reward margin")
b.set_xlabel("Step"); b.set_ylabel("Mean log-prob per token, held-out pairs"); b.set_title("Chosen (solid) and rejected (dotted)")
for ax in (a, b):
    ax.grid(alpha=0.3)
a.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(HERE / "fig-19-1-margins.png")
print("wrote fig-19-1-margins.png")

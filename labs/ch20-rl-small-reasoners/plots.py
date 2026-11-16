"""Chapter 20 figure: training reward and reply length per GRPO step, 10-step rolling mean.
Reads runs/RUN.jsonl for each run that exists; writes fig-20-1-reward-length.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = [("grpo-hm", "GRPO, exact reward (Lab 20b)", "#1f77b4", "-"),
        ("grpo-lenient", "GRPO, lenient reward (Lab 20c)", "#d62728", "--"),
        ("grpo-orig", "Original GRPO loss", "#2ca02c", ":")]


def roll(xs, k=10):
    return [sum(xs[max(0, i - k + 1):i + 1]) / len(xs[max(0, i - k + 1):i + 1]) for i in range(len(xs))]


fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=300)
for run, label, c, ls in RUNS:
    p = HERE / "runs" / f"{run}.jsonl"
    if not p.exists():
        continue
    rows = [json.loads(l) for l in p.read_text().splitlines() if '"reward"' in l]
    st = [r["step"] for r in rows]
    a.plot(st, roll([r["reward"] for r in rows]), color=c, ls=ls, label=label)
    if "minutes_ok" in rows[0] and run == "grpo-lenient":
        a.plot(st, roll([r.get("true_exact", r["minutes_ok"]) for r in rows]), color=c, ls=":", alpha=0.7,
               label="Lab 20c, strictly correct share")
    b.plot(st, roll([r["mean_len"] for r in rows]), color=c, ls=ls, label=label)
a.set_xlabel("Step (4 prompts x 8 samples)"); a.set_ylabel("Mean reward, 10-step rolling"); a.set_title("Training reward")
b.set_xlabel("Step"); b.set_ylabel("Mean reply tokens, 10-step rolling"); b.set_title("Reply length")
for ax in (a, b):
    ax.grid(alpha=0.3)
a.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(HERE / "fig-20-1-reward-length.png")
print("wrote fig-20-1-reward-length.png")

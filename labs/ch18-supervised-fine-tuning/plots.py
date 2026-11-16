"""Chapter 18 figure: held-out web bits per byte against SFT step for each run (the forgetting curve).
Reads results-curve-RUN.json; writes fig-18-1-forgetting.png."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RUNS = [("masked", "Masked (recipe)", "#1f77b4", "-"), ("unmasked", "Unmasked (Lab 18)", "#d62728", "-"),
        ("noend", "No end token (Lab 18b)", "#ff7f0e", "--"), ("replay", "Masked + 25% replay", "#2ca02c", "-")]
fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
for run, label, colour, style in RUNS:
    p = HERE / f"results-curve-{run}.json"
    if not p.exists():
        continue
    rows = [r for r in json.loads(p.read_text()) if "bpb_web" in r]
    ax.plot([r["step"] for r in rows], [r["bpb_web"] for r in rows], style, color=colour, marker="o", label=label)
ax.axhline(0.8234, color="#555555", lw=1, ls=":", label="Base model before SFT")
ax.set_xlabel("SFT step (batch of 8)"); ax.set_ylabel("Held-out web, bits per byte (lower is better)")
ax.set_title("Forgetting during SFT of SmolLM2-135M")
ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(HERE / "fig-18-1-forgetting.png")
print("wrote fig-18-1-forgetting.png")

"""Figures 17.x: the pilot run's loss and held-out bits per byte against tokens seen,
and Lab 17's repeated-slice run against the full-stream run."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def rows(name):
    return [json.loads(l) for l in (HERE / "runs" / f"{name}.jsonl").read_text().splitlines() if l.strip()]


def tokens_per_step(name):
    c = json.loads((HERE / "configs" / f"{name}.json").read_text())
    return c["model"]["context_length"] * c["train"]["micro_batch"] * c["train"].get("accum", 1)


def pilot():
    r = rows("pilot-30m")
    tps = tokens_per_step("pilot-30m")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    xs = [x["step"] * tps / 1e6 for x in r]
    ax.plot(xs, [x["loss"] for x in r], color="#1f5fa8", lw=2.2, label="training loss (nats per token)")
    ev = [x for x in r if "bpb_web" in x]
    ax2 = ax.twinx()
    ax2.plot([x["step"] * tps / 1e6 for x in ev], [x["bpb_web"] for x in ev], "o-", color="#0f7b6c", lw=2.2, label="held-out web, bits per byte")
    ax2.plot([x["step"] * tps / 1e6 for x in ev], [x["bpb_notes"] for x in ev], "s--", color="#b5321f", lw=2.2, label="Harrow notes, bits per byte")
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("training loss, nats per token")
    ax2.set_ylabel("held-out bits per byte")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=11, loc="upper right")
    ax.set_title("The pilot run: loss and held-out bits per byte")
    fig.tight_layout(); fig.savefig(HERE / "fig-17-1-pilot-curves.png")


def repeat():
    fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
    for name, c in [("small-repeat", "#b5321f"), ("small-full", "#1f5fa8")]:
        p = HERE / "runs" / f"{name}.jsonl"
        if not p.exists():
            continue
        ev = [x for x in rows(name) if "bpb_web" in x]
        s = [x["step"] for x in ev]
        ax.plot(s, [x["bpb_web"] for x in ev], "-", color=c, lw=2.4, label=f"{name}: held-out web")
        ax.plot(s, [x["bpb_train"] for x in ev], ":", color=c, lw=2.4, label=f"{name}: training-data probe")
    ax.set_xlabel("training step (4,096 tokens per step)")
    ax.set_ylabel("bits per byte")
    ax.set_title("A 500,000-token slice repeated against the full stream")
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout(); fig.savefig(HERE / "fig-17-2-repeat-vs-full.png")


if __name__ == "__main__":
    pilot(); repeat(); print("written")

"""Figures 16.x: the NaN ladder (results-nan.json) and optimiser/schedule curves (results-optim.json)."""
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common16 import HERE

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def smooth(v, k=9):
    out = []
    for i in range(len(v)):
        if v[i] is None:
            out.append(None)
            continue
        w = [x for x in v[max(0, i - k + 1):i + 1] if x is not None]
        out.append(sum(w) / len(w) if w else None)
    return out


r = json.loads((HERE / "results-nan.json").read_text())
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
styles = [("failure", "#b5321f", "-", "fp16, no loss scaling, lr 3e-2, no warm-up or clip"),
          ("2. + loss scaling", "#c77c02", "--", "+ loss scaling"),
          ("3. + warm-up 50 and clip 1.0", "#5b3fa0", "-.", "+ warm-up and clipping"),
          ("4. + QK-norm and z-loss 1e-4", "#1f5fa8", ":", "+ QK-norm and z-loss"),
          ("5. bf16, lr 3e-3, warm-up, clip (the Chapter 5 recipe)", "#0f7b6c", "-", "bf16, lr 3e-3, warm-up, clip")]
for key, c, ls, lab in styles:
    v = [x if isinstance(x, float) else None for x in r[key]["curve"]]
    ax.plot(range(len(v)), smooth(v), ls, color=c, lw=2.4, label=lab)
    nan = r[key]["summary"]["first_nan_step"]
    if nan is not None and key == "failure":
        ax.axvline(nan, color=c, lw=1, ls=":")
        ax.annotate(f"first NaN, step {nan}", (nan, 3.6), xytext=(nan + 12, 4.3), color=c,
                    arrowprops=dict(arrowstyle="->", color=c), fontsize=11.5)
ax.set_xlabel("training step")
ax.set_ylabel("training loss, nats per byte (9-step mean)")
ax.set_ylim(1.8, 5.6)
ax.set_title("A NaN at step 113, and the ladder of fixes")
ax.legend(frameon=False, fontsize=10.5, loc="upper right")
fig.tight_layout(); fig.savefig(HERE / "fig-16-1-nan-ladder.png")

o = json.loads((HERE / "results-optim.json").read_text())
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
cols = {"adamw cosine 600": ("#1f5fa8", "-"), "muon cosine 600": ("#b5321f", "-"), "adamw wsd 600": ("#0f7b6c", "--"),
        "adamw wsd 375 (branch at 300)": ("#0f7b6c", ":"), "adamw cosine 375": ("#1f5fa8", ":")}
for row in o:
    c, ls = cols[row["run"]]
    xs, ys = zip(*row["curve"])
    ax.plot(xs, smooth(list(ys), 3), ls, color=c, lw=2.4, label=f"{row['run']} (held-out {row['held_out']:.3f})")
ax.set_xlabel("training step"); ax.set_ylabel("training loss, nats per byte")
ax.set_ylim(1.4, 3.4)
ax.set_title("Optimisers and schedules at equal steps")
ax.legend(frameon=False, fontsize=10.5, loc="upper right")
fig.tight_layout(); fig.savefig(HERE / "fig-16-2-optimisers.png")
print("written")

s = json.loads((HERE / "results-optim-sweep.json").read_text())
fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
for opt, c, mk in (("adamw", "#1f5fa8", "o"), ("muon", "#b5321f", "s")):
    rows = [r for r in s if r["optimizer"] == opt]
    xs, ys = [r["lr"] for r in rows], [r["held_out"] for r in rows]
    ax.plot(xs, ys, "-" + mk, color=c, lw=2.4, ms=9, label=f"{'AdamW' if opt == 'adamw' else 'Muon hybrid'}")
    b = min(rows, key=lambda r: r["held_out"])
    ax.annotate(f"best {b['held_out']:.3f}", (b["lr"], b["held_out"]), xytext=(b["lr"] * 1.15, b["held_out"] - 0.06),
                color=c, fontsize=12)
ax.set_xscale("log"); ax.set_xlabel("peak learning rate (log scale)"); ax.set_ylabel("held-out loss after 600 steps, nats per byte")
ax.set_title("Each optimiser has its own best learning rate")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE / "fig-16-3-lr-sweep.png")
print("sweep written")

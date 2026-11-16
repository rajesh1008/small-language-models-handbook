"""Lab 16: a loss that becomes NaN at step 70-something, found and fixed.

Failure: fp16 autocast without loss scaling, a hot learning rate (3e-2), no warm-up, no clipping.
Diagnosis: instrument every step (largest attention score, residual value and logit) and find the
first non-finite value. Recovery: a ladder of fixes, each run logged per step for Figure 16.4.
Usage: python lab_nan_loss.py [--steps 300]
"""
import argparse, json, math
import torch
from common16 import HERE, TrainConfig, batcher, data, held_out, model, train
import sparrow.model.attention as attn_mod

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=300); a = ap.parse_args()
d = data(); gb = batcher(d["train"])
HOT = dict(lr=3e-2, warmup=0, clip=None, precision="fp16", loss_scaling=False, skip_nonfinite=False)

# --- instruments: wrap the attention-score function and hook the blocks and the head -----------------
probe = {"score": 0.0, "resid": 0.0, "logit": 0.0}
_orig = attn_mod.attention_weights


def watched(q, k, scale=True, causal=True):
    s = (q @ k.transpose(-2, -1)) / (math.sqrt(q.shape[-1]) if scale else 1)
    probe["score"] = max(probe["score"], s.detach().float().abs().nan_to_num(posinf=1e9).max().item())
    return _orig(q, k, scale, causal)


def instrument(m):
    attn_mod.attention_weights = watched
    for b in m.blocks:
        b.register_forward_hook(lambda mod, i, o: probe.__setitem__("resid", max(probe["resid"], o.detach().float().abs().nan_to_num(posinf=1e9).max().item())))
    m.lm_head.register_forward_hook(lambda mod, i, o: probe.__setitem__("logit", max(probe["logit"], o.detach().float().abs().nan_to_num(posinf=1e9).max().item())))


def run(name, model_kw=None, steps=a.steps, trace=False, **tc):
    m = model(**(model_kw or {}))
    rows = []
    if trace:
        instrument(m)

        def get(n, g):                     # one batch per step; reset the probe at each step
            if probe["score"] or probe["resid"]:
                rows.append(dict(probe)); [probe.__setitem__(k, 0.0) for k in probe]
            return gb(n, g)
    else:
        get = gb
    h = train(m, get, TrainConfig(steps=steps, micro_batch=16, log_every=1, **tc))
    attn_mod.attention_weights = _orig
    losses = [r["loss"] for r in h]
    first_nan = next((r["step"] for r in h if not isinstance(r["loss"], float)), None)
    finite = [l for l in losses if isinstance(l, float)]
    spikes = sum(1 for i in range(10, len(finite)) if finite[i] > 1.5 * min(finite[i - 10:i]))
    summary = {"run": name, "first_nan_step": first_nan, "skipped_steps": sum(r["skipped"] for r in h),
               "spikes": spikes, "final_train_loss": finite[-1] if finite else None,
               "held_out_loss": held_out(m, d["test"]) if first_nan is None or tc.get("skip_nonfinite", True) else None}
    print(json.dumps(summary), flush=True)
    return summary, h, rows


out = {}
s, h, rows = run("failure: fp16, no loss scaling, lr 3e-2, no warm-up, no clip", trace=True, **HOT)
out["failure"] = {"summary": s, "curve": [r["loss"] for r in h], "trace": rows}
nan_at = s["first_nan_step"]
if nan_at is not None:
    print("instrument trace before the first NaN (largest |value| seen in the step's forward pass):")
    for i in range(max(0, nan_at - 6), min(len(rows), nan_at + 1)):
        r = rows[i]
        print(f"  step {i:4d} | attention score {r['score']:>10.1f} | residual {r['resid']:>10.1f} | logit {r['logit']:>10.1f}")

LADDER = [
    ("1. skip non-finite steps", {}, dict(HOT, skip_nonfinite=True)),
    ("2. + loss scaling", {}, dict(HOT, loss_scaling=True)),
    ("3. + warm-up 50 and clip 1.0", {}, dict(HOT, loss_scaling=True, warmup=50, clip=1.0)),
    ("4. + QK-norm and z-loss 1e-4", {"qk_norm": True}, dict(HOT, loss_scaling=True, warmup=50, clip=1.0, z_loss=1e-4)),
    ("5. bf16, lr 3e-3, warm-up, clip (the Chapter 5 recipe)", {}, dict(lr=3e-3, warmup=50, clip=1.0, precision="bf16")),
]
for name, mk, tc in LADDER:
    s, h, _ = run(name, mk, **tc)
    out[name] = {"summary": s, "curve": [r["loss"] for r in h]}
(HERE / "results-nan.json").write_text(json.dumps(out))

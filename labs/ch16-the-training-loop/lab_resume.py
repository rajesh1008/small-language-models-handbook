"""Lab 16b: crash at step 200, resume, and compare with a run that never stopped.

Three ways to continue after a crash: full state (weights, optimiser, step, RNG, data position);
weights only (fresh AdamW, schedule and data stream restarted, the commonest homemade checkpoint);
and a torn write (a checkpoint killed half-way through saving, with and without the atomic rename).
Usage: python lab_resume.py [--steps 400]
"""
import argparse, json, os, shutil, signal, subprocess, sys, time
import torch
from common16 import HERE, TrainConfig, batcher, data, held_out, model, train
from sparrow.train import checkpoint

ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=400); a = ap.parse_args()
d = data(); gb = batcher(d["train"])
CK = HERE / "runs-resume"
shutil.rmtree(CK, ignore_errors=True)
base = dict(steps=a.steps, micro_batch=16, lr=3e-3, warmup=40, log_every=1, precision="fp32")
half = a.steps // 2

m0 = model(); straight = train(m0, gb, TrainConfig(**base))
ref = {r["step"]: r["loss"] for r in straight}

m1 = model(); train(m1, gb, TrainConfig(**base, ckpt_dir=str(CK / "full"), ckpt_every=50, stop_at=half))
m1 = model(seed=99)                                     # a new process would start from fresh weights
full = train(m1, gb, TrainConfig(**base, ckpt_dir=str(CK / "full"), ckpt_every=50))

m2 = model(); train(m2, gb, TrainConfig(**base, stop_at=half))
w = {k: v.clone() for k, v in m2.state_dict().items()}
m2 = model(); m2.load_state_dict(w)                      # weights only; then "carry on" for the remaining steps
rest = train(m2, gb, TrainConfig(**{**base, "steps": a.steps - half}))


def gap(rows, offset=0):
    diffs = [abs(r["loss"] - ref[r["step"] + offset]) for r in rows if r["step"] + offset in ref]
    return max(diffs), sum(diffs) / len(diffs)


res = {"straight_final": straight[-1]["loss"], "straight_held_out": held_out(m0, d["test"], n=96),
       "full_resume_max_abs_diff": gap([r for r in full if r["step"] >= half])[0],
       "full_held_out": held_out(m1, d["test"], n=96),
       "weights_only_first10_after": [r["loss"] for r in rest[:10]],
       "straight_first10_after": [ref[half + i] for i in range(10)],
       "weights_only_mean_abs_diff": round(gap(rest, half)[1], 4), "weights_only_final": rest[-1]["loss"],
       "weights_only_held_out": held_out(m2, d["test"], n=96)}
print(json.dumps(res, indent=1))

# --- torn writes: kill a save half-way, then try to load -------------------------------------------
big = HERE / "runs-resume" / "torn"
big.mkdir(parents=True, exist_ok=True)
CHILD = r'''
import sys, torch, os
sys.path.insert(0, %r)
from sparrow.train import checkpoint
mode, d = sys.argv[1], sys.argv[2]
m = torch.nn.Linear(4096, 4096); opt = torch.optim.AdamW(m.parameters())
m(torch.randn(2, 4096)).sum().backward(); opt.step()
if mode == "plain":
    torch.save({"step": 1, "model": m.state_dict()}, os.path.join(d, "ckpt.pt"))
    print("first save done", flush=True)
    for step in range(2, 100):
        torch.save({"step": step, "model": m.state_dict(), "optimizer": opt.state_dict()}, os.path.join(d, "ckpt.pt"))
else:
    checkpoint.save(d, 1, m, opt, keep=1)
    print("first save done", flush=True)
    for step in range(2, 100):
        checkpoint.save(d, step, m, opt, keep=1)
''' % str(HERE.parents[1])
torn = {}
DELAYS = [0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6]
for mode in ("plain", "atomic"):
    ok, fails = 0, []
    for delay in DELAYS:
        dd = big / mode
        shutil.rmtree(dd, ignore_errors=True); dd.mkdir()
        p = subprocess.Popen([sys.executable, "-c", CHILD, mode, str(dd)], stdout=subprocess.PIPE, text=True)
        p.stdout.readline()
        time.sleep(delay)                                # somewhere inside a later save, or between saves
        p.send_signal(signal.SIGKILL); p.wait()
        try:
            if mode == "plain":
                torch.load(dd / "ckpt.pt", weights_only=False)
            else:
                mm = torch.nn.Linear(4096, 4096); oo = torch.optim.AdamW(mm.parameters())
                checkpoint.load_latest(dd, mm, oo)
            ok += 1
        except Exception as e:                           # noqa: BLE001
            fails.append(f"{type(e).__name__}: {str(e)[:70]}")
    torn[mode] = {"kills": len(DELAYS), "loadable": ok, "errors": sorted(set(fails))}
print(json.dumps(torn, indent=1))
(HERE / "results-resume.json").write_text(json.dumps({**res, "torn": torn}))
shutil.rmtree(big, ignore_errors=True)

"""Chapter 17: pretrain Sparrow on the tokenized mixture with the Chapter 16 loop.

python pretrain.py configs/pilot-30m.json            # run (resumes automatically from its checkpoint dir)
python pretrain.py configs/pilot-30m.json --bench 20 # time 20 steps, print tokens/s and exit

The config JSON has "model" (SparrowConfig fields, or "preset"), "train" (TrainConfig fields), "data"
({"train": "data/train.bin", "slice_tokens": null}) and "eval" ({"every": 200, "batches": 16}).
Held-out quality is reported in bits per byte, using the measured bytes per token of each split.
"""
import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(int(os.environ.get("LAB_THREADS", "6")))
from sparrow.model.config import PRESETS, SparrowConfig, flops_per_token, param_count  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.train.loop import TrainConfig, train  # noqa: E402

META = json.loads((HERE / "data/meta.json").read_text())


def tokens(path, slice_tokens=None):
    a = np.memmap(HERE / path, dtype=np.uint16, mode="r")
    return a[:slice_tokens] if slice_tokens else a


def batcher(arr, T):
    n = len(arr) - T - 1
    def get(bs, g):
        ix = torch.randint(n, (bs,), generator=g).tolist()
        x = torch.from_numpy(np.stack([arr[i:i + T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([arr[i + 1:i + T + 1] for i in ix]).astype(np.int64))
        return x, y
    return get


def check_data(arr, cfg, n=4096):
    """Startup smoke test: IDs in range, end-of-text present, a window decodes with its shifted target."""
    from tokenizers import Tokenizer
    head = np.asarray(arr[: min(len(arr), 2_000_000)])
    assert int(head.max()) < cfg.vocab_size, f"token id {int(head.max())} >= vocab {cfg.vocab_size}"
    eot = META["eot"]
    where = np.flatnonzero(head == eot)
    assert len(where), "no end-of-text token in the first 2M tokens"
    tok = Tokenizer.from_file(str(ROOT / "labs/ch14-training-a-tokenizer" / META["tokenizer"]))
    i = int(max(0, where[0] - 12))
    x, y = head[i:i + 24], head[i + 1:i + 25]
    assert (x[1:] == y[:-1]).all()
    return {"max_id": int(head.max()), "eot_in_head": int(len(where)),
            "sample": tok.decode(x.tolist(), skip_special_tokens=False)[:160]}


def make_eval(cfg, every, batches, bs=8, train_arr=None):
    T = cfg.context_length
    splits = {"web": (tokens("data/val_web.bin"), META["val_web"]["bytes_per_token"]),
              "notes": (tokens("data/val_notes.bin"), META["val_notes"]["bytes_per_token"])}
    if train_arr is not None:                       # fixed batches from the data the model trains on
        splits["train"] = (train_arr, META["train"]["bytes_per_token"])
    fixed = {}
    for k, (arr, _) in splits.items():
        g = torch.Generator().manual_seed(0)
        fixed[k] = [batcher(arr, T)(bs, g) for _ in range(batches)]
    calls = {"n": 0}
    def evaluate(model):
        calls["n"] += 1
        if (calls["n"] - 1) % every:
            return {}
        out = {}
        for k, bl in fixed.items():
            nll = sum(model(x, y)[1].item() for x, y in bl) / len(bl)
            out[f"bpb_{k}"] = round(nll / math.log(2) / splits[k][1], 4)
        return out
    return evaluate


def build(spec):
    m = dict(spec["model"])
    cfg = PRESETS[m.pop("preset")].scaled(**m) if "preset" in m else SparrowConfig(**m).validate()
    return cfg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    spec = json.loads(Path(a.config).read_text())
    name = Path(a.config).stem
    cfg = build(spec)
    tc = TrainConfig(**{**spec["train"], "ckpt_dir": str(HERE / "runs" / name), "log_path": str(HERE / "runs" / f"{name}.jsonl")})
    (HERE / "runs").mkdir(exist_ok=True)
    arr = tokens(spec["data"]["train"], spec["data"].get("slice_tokens"))
    get = batcher(arr, cfg.context_length)
    print(json.dumps({"data_check": check_data(arr, cfg)}), flush=True)
    torch.manual_seed(tc.seed)
    model = Sparrow(cfg)
    pc = param_count(cfg)
    tok_per_step = tc.micro_batch * tc.accum * cfg.context_length
    info = {"run": name, "params": pc["total"], "non_embedding": pc["non_embedding"], "tokens_per_step": tok_per_step,
            "planned_tokens": tok_per_step * tc.steps, "train_tokens_available": len(arr),
            "gflop_per_token": round(flops_per_token(cfg) / 1e9, 4), "threads": torch.get_num_threads()}
    print(json.dumps(info), flush=True)
    if a.bench:
        tc2 = TrainConfig(**{**spec["train"], "steps": a.bench + 3, "log_every": 1000})
        t = {}
        def ev(m):
            t.setdefault("t0", time.time()); t["n"] = t.get("n", 0) + 1
            return {}
        t0 = time.time(); train(model, get, TrainConfig(**{**spec["train"], "steps": 3, "log_every": 1000}))
        t1 = time.time(); train(model, get, TrainConfig(**{**spec["train"], "steps": a.bench, "log_every": 1000}))
        dt = time.time() - t1
        r = {**info, "bench_steps": a.bench, "s_per_step": round(dt / a.bench, 3), "tokens_per_s": round(tok_per_step * a.bench / dt),
             "achieved_gflops": round(tok_per_step * a.bench / dt * flops_per_token(cfg) / 1e9, 1)}
        print(json.dumps(r), flush=True)
        with open(HERE / "results-bench.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        return
    ev = spec.get("eval", {"every": 10, "batches": 16})
    t0 = time.time()
    hist = train(model, get, tc, evaluate=make_eval(cfg, ev["every"], ev["batches"], train_arr=arr if ev.get("train_probe") else None))
    summary = {**info, "wall_s_this_session": round(time.time() - t0), "final": hist[-1] if hist else None}
    print(json.dumps(summary), flush=True)
    (HERE / "runs" / f"{name}.summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

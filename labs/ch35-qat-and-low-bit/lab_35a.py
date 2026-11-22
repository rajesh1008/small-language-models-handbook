"""Lab 35a: a short 4-bit QAT loop on the masked 135M extractor vs an honest PTQ row.

Frozen per-tensor scales from the original W, STE, Adam, snap on at eval,
extract-v1 after the loop (and a PTQ look first). Default 40 steps, modest lr.
Writes results-35a.json. Do not invent numbers.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from lab_sft import extraction  # noqa: E402
from sparrow.posttrain.sft import IGNORE, collate, load_jsonl, render  # noqa: E402
from sparrow.quant.affine import Affine, from_minmax  # noqa: E402
from sparrow.quant.qat import fake_quant  # noqa: E402

MODEL = CH18 / "runs/masked-model"


class FrozenFakeLinear(nn.Module):
    def __init__(self, linear: nn.Linear, qmin=-8, qmax=7):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().float().clone())
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().float().clone())
        w = self.weight.detach()
        aff = from_minmax(float(w.min()), float(w.max()), qmin=qmin, qmax=qmax, symmetric=True)
        self.aff = Affine(aff.scale, aff.zero, aff.qmin, aff.qmax)

    def snapped(self):
        return fake_quant(self.weight, self.aff)

    def forward(self, x):
        y = x.float() @ self.snapped().T
        if self.bias is not None:
            y = y + self.bias
        return y.to(dtype=x.dtype)


def wrap(model, qmin, qmax):
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            parent_name, _, child = name.rpartition(".")
            parent = model if not parent_name else dict(model.named_modules())[parent_name]
            setattr(parent, child, FrozenFakeLinear(mod, qmin=qmin, qmax=qmax))
            n += 1
    return n


def score(model, tok, stop):
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    model.config.use_cache = True
    model.eval()
    _rows, summ = extraction(model, tok, items, stop, split=False)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--train-n", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    train = [render(e["messages"], tok) for e in load_jsonl(CH18 / "sft-train.jsonl")[: args.train_n]]
    report = {"steps": args.steps, "lr": args.lr, "train_n": args.train_n, "qmin": -8, "qmax": 7}
    t_all = time.time()

    # PTQ: wrap, no training, snap on
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    n = wrap(model, -8, 7)
    report["n_wrapped"] = n
    report["ptq"] = {**score(model, tok, stop), "seconds": round(time.time() - t0, 1)}
    print("ptq", report["ptq"], flush=True)

    # QAT: continue from the same wraps (weights still original until we step)
    model.train()
    model.config.use_cache = False
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    t1 = time.time()
    step = 0
    while step < args.steps:
        for i in range(0, len(train), args.batch):
            if step >= args.steps:
                break
            batch = train[i:i + args.batch]
            x, y, att = collate(batch, pad)
            out = model(input_ids=x, attention_mask=att)
            logits = out.logits[:, :-1]
            tgt = y[:, 1:]
            keep = tgt != IGNORE
            if keep.any():
                loss = nn.functional.cross_entropy(logits[keep], tgt[keep])
                opt.zero_grad()
                loss.backward()
                opt.step()
            step += 1
    report["qat"] = {**score(model, tok, stop), "train_seconds": round(time.time() - t1, 1)}
    report["seconds"] = round(time.time() - t_all, 1)
    dest = HERE / "results-35a.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report}, indent=2)[:2000])


if __name__ == "__main__":
    main()

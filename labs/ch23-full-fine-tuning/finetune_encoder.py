"""Chapter 23, Lab 23a: full fine-tuning of an encoder for message routing (9 labels).

Every weight is trained, including the new classification head. The loop is written out rather than
hidden in a Trainer, so each step in the chapter maps to a line here.

    python finetune_encoder.py --model jhu-clsp/ettin-encoder-150m --name enc150
    python finetune_encoder.py --model jhu-clsp/ettin-encoder-150m --lr 1e-3 --name enc150-lr1e3   # the failure
    python finetune_encoder.py --model jhu-clsp/ettin-encoder-150m --freeze-body --lr 1e-3 --name enc150-probe
Writes results-encoder-NAME.json and items-encoder-NAME.jsonl.
"""
import argparse
import resource
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import HERE, batches, class_weights, isfinite, jl, lr_at, report, softmax_conf, timed
from route_data import LABELS


def encode(tok, rows, max_len):
    enc = tok([r["text"] for r in rows], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    y = torch.tensor([LABELS.index(r["label"]) for r in rows])
    return enc, y


@torch.no_grad()
def predict(model, tok, rows, max_len, bs=32):
    model.eval()
    preds, confs = [], []
    for b in batches(rows, bs):
        enc, _ = encode(tok, b, max_len)
        c, i = softmax_conf(model(**enc).logits)
        confs += c
        preds += [LABELS[j] for j in i]
    return preds, confs


def train(model, tok, train_rows, dev_rows, a, log=print):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.01)
    steps_per_epoch = (len(train_rows) + a.batch - 1) // a.batch
    total = steps_per_epoch * a.epochs
    w = class_weights(train_rows) if a.class_weights else None
    rng = random.Random(a.seed)
    best, best_state, step, history = -1.0, None, 0, []
    for ep in range(a.epochs):
        model.train()
        for b in batches(train_rows, a.batch, rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr)
            enc, y = encode(tok, b, a.max_len)
            loss = F.cross_entropy(model(**enc).logits.float(), y, weight=w)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 10 == 0:
                log(json.dumps({"step": step, "loss": round(loss.item(), 4), "grad_norm": round(float(gn), 3)}))
            if not isfinite(loss.item()):
                log(json.dumps({"step": step, "loss": str(loss.item()), "event": "nonfinite"}))
                history.append({"epoch": ep + 1, "event": "nonfinite_loss", "step": step, "loss": str(loss.item())})
                return history
        gold = [r["label"] for r in dev_rows]
        pred, conf = predict(model, tok, dev_rows, a.max_len)
        from collections import Counter
        r = report(gold, pred, conf)
        history.append({"epoch": ep + 1, "dev_macro_f1": r["macro_f1"], "dev_accuracy": r["accuracy"],
                        "pred_dist": dict(Counter(pred))})
        log(json.dumps(history[-1]))
        if r["macro_f1"] > best:
            best = r["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="jhu-clsp/ettin-encoder-150m")
    ap.add_argument("--name", default="enc")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--class-weights", action="store_true")
    ap.add_argument("--freeze-body", action="store_true", help="train only the head (a linear probe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "4")))
    ap.add_argument("--data-dir", default=str(HERE))
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    d = a.data_dir
    tr, dev, te = jl(f"{d}/route-train.jsonl"), jl(f"{d}/route-dev.jsonl"), jl(f"{d}/route-test.jsonl")
    hard = jl(f"{d}/route-hard.jsonl") if Path(f"{d}/route-hard.jsonl").exists() else []
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    if a.freeze_body:
        head = {n for n, _ in model.named_parameters() if n.startswith(("classifier", "score", "head"))}
        for n, p in model.named_parameters():
            p.requires_grad_(n in head)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history, secs = timed(lambda: train(model, tok, tr, dev, a))
    crashed = any(h.get("event") == "nonfinite_loss" for h in history)
    (pred, conf), test_secs = timed(lambda: predict(model, tok, te, a.max_len, bs=1))
    gold = [r["label"] for r in te]
    from collections import Counter
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
    out = {"name": a.name, "model": a.model, "lr": a.lr, "epochs": a.epochs, "freeze_body": a.freeze_body,
           "class_weights": a.class_weights, "trainable_params": n_train, "train_seconds": round(secs),
           "ms_per_message": round(1000 * test_secs / max(1, len(te)), 1),
           "peak_rss_gb": round(peak_gb, 2), "nonfinite": crashed,
           "history": history, "test": report(gold, pred, conf),
           "test_pred_dist": dict(Counter(pred))}
    if hard:
        hp, hc = predict(model, tok, hard, a.max_len)
        out["hard"] = report([r["label"] for r in hard], hp, hc)
        out["hard"]["by_group"] = {g: f"{sum(p == r['label'] for p, r in zip(hp, hard) if r['group'] == g)}/{sum(r['group'] == g for r in hard)}"
                                   for g in ("injection", "noisy", "combined", "unfinished")}
    dest = Path(a.out_dir) / "runs" / f"{a.name}-model"
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dest)
    tok.save_pretrained(dest)
    (Path(a.out_dir) / f"results-encoder-{a.name}.json").write_text(json.dumps(out, indent=1))
    (Path(a.out_dir) / f"items-encoder-{a.name}.jsonl").write_text(
        "".join(json.dumps({"text": r["text"], "gold": g, "pred": p, "conf": round(c, 4)}) + "\n"
                for r, g, p, c in zip(te, gold, pred, conf)))
    print(json.dumps({k: v for k, v in out.items() if k != "history"} | {"test": {k: out["test"][k] for k in ("accuracy", "macro_f1", "ece")}}))
    return out


if __name__ == "__main__":
    main()

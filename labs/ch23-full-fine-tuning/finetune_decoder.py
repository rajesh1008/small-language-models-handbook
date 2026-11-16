"""Chapter 23, Lab 23b: the same routing task with a decoder, three ways.

  --mode zero-shot  no training: score each label's log-probability after an instruction prompt (the base row)
  --mode generate   full fine-tune to write the label as the assistant reply (loss on the label tokens only)
  --mode head       full fine-tune with a classification head on the last real token's hidden state

Prediction in zero-shot and generate modes is *constrained*: the label with the highest total log-probability
wins, so every prediction is one of the nine labels and no parser is needed.

    python finetune_decoder.py --model HuggingFaceTB/SmolLM2-360M-Instruct --mode zero-shot --name dec360-zs
    python finetune_decoder.py --model HuggingFaceTB/SmolLM2-360M-Instruct --mode generate --name dec360-gen
    python finetune_decoder.py --model HuggingFaceTB/SmolLM2-360M-Instruct --mode head --name dec360-head
"""
import argparse
import json
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from common import HERE, batches, isfinite, jl, lr_at, report, softmax_conf, timed
from route_data import LABELS

SYSTEM = ("Route the technician's message. Reply with one word: report (a finished repair with details), "
          "arrival, cancel, delay, question, request, social, stock or unfixed (on site but not fixed).")
IGNORE = -100


def prompt_ids(tok, text):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)


def label_ids(tok, lab):
    return tok(lab, add_special_tokens=False)["input_ids"]


def pad_batch(seqs, labels, pad_id):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id)
    y = torch.full((len(seqs), L), IGNORE)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, t) in enumerate(zip(seqs, labels)):
        x[i, :len(s)] = torch.tensor(s)
        y[i, :len(t)] = torch.tensor(t)
        att[i, :len(s)] = 1
    return x, y, att


def gen_example(tok, text, lab):
    """Prompt + label tokens; only the label tokens are targets (the Chapter 18 rule)."""
    p, l = prompt_ids(tok, text), label_ids(tok, lab)
    return p + l, [IGNORE] * len(p) + l


@torch.no_grad()
def score_labels(model, tok, text):
    """Total log-probability of each label after the prompt. One forward pass per label: 9 per message."""
    p = prompt_ids(tok, text)
    scores = []
    for lab in LABELS:
        l = label_ids(tok, lab)
        x = torch.tensor([p + l])
        logp = torch.log_softmax(model(input_ids=x).logits[0, len(p) - 1:-1].float(), -1)
        scores.append(float(logp.gather(1, torch.tensor(l)[:, None]).sum()))
    return torch.tensor(scores)


def predict(model, tok, rows, mode):
    model.eval()
    preds, confs = [], []
    for r in rows:
        if mode == "head":
            enc = tok(r["text"], return_tensors="pt", truncation=True, max_length=160)
            with torch.no_grad():
                logits = model(**enc).logits[0]
        else:
            logits = score_labels(model, tok, r["text"])
        c, i = softmax_conf(logits[None])
        confs += c
        preds.append(LABELS[i[0]])
    return preds, confs


def train(model, tok, rows, dev, a, log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    total = ((len(rows) + a.batch - 1) // a.batch) * a.epochs
    rng, step, history, best, best_state = random.Random(a.seed), 0, [], -1.0, None
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for ep in range(a.epochs):
        model.train()
        for b in batches(rows, a.batch, rng):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, a.lr)
            if a.mode == "head":
                enc = tok([r["text"] for r in b], return_tensors="pt", padding=True, truncation=True, max_length=160)
                y = torch.tensor([LABELS.index(r["label"]) for r in b])
                loss = F.cross_entropy(model(**enc).logits.float(), y)
            else:
                ex = [gen_example(tok, r["text"], r["label"]) for r in b]
                x, y, att = pad_batch([s for s, _ in ex], [t for _, t in ex], pad)
                logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=IGNORE)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 10 == 0:
                log(json.dumps({"step": step, "loss": round(loss.item(), 4)}))
            if not isfinite(loss.item()):
                raise RuntimeError(f"loss is {loss.item()} at step {step}")
        pred, conf = predict(model, tok, dev, a.mode)
        r = report([x["label"] for x in dev], pred, conf)
        history.append({"epoch": ep + 1, "dev_macro_f1": r["macro_f1"], "dev_accuracy": r["accuracy"]})
        log(json.dumps(history[-1]))
        if r["macro_f1"] > best:
            best, best_state = r["macro_f1"], {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    ap.add_argument("--mode", choices=["zero-shot", "generate", "head"], default="generate")
    ap.add_argument("--name", default="dec")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpointing", action="store_true")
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
    if a.mode == "head":
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=len(LABELS))
        model.config.pad_token_id = tok.pad_token_id     # the head reads the last non-pad token
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model)
    if a.checkpointing:
        model.gradient_checkpointing_enable()
    history, secs = ([], 0.0) if a.mode == "zero-shot" else timed(lambda: train(model, tok, tr, dev, a))
    (pred, conf), test_secs = timed(lambda: predict(model, tok, te, a.mode))
    gold = [r["label"] for r in te]
    out = {"name": a.name, "model": a.model, "mode": a.mode, "lr": a.lr, "epochs": a.epochs,
           "params": sum(p.numel() for p in model.parameters()), "train_seconds": round(secs),
           "ms_per_message": round(1000 * test_secs / len(te), 1), "history": history, "test": report(gold, pred, conf)}
    if hard:
        hp, hc = predict(model, tok, hard, a.mode)
        out["hard"] = report([r["label"] for r in hard], hp, hc)
        out["hard"]["by_group"] = {g: sum(p == r["label"] for p, r in zip(hp, hard) if r["group"] == g) for g in ("injection", "noisy", "combined", "unfinished")}
    (Path(a.out_dir) / f"results-decoder-{a.name}.json").write_text(json.dumps(out, indent=1))
    (Path(a.out_dir) / f"items-decoder-{a.name}.jsonl").write_text(
        "".join(json.dumps({"text": r["text"], "gold": g, "pred": p, "conf": round(c, 4)}) + "\n"
                for r, g, p, c in zip(te, gold, pred, conf)))
    print(json.dumps({k: out[k] for k in ("name", "mode", "train_seconds", "ms_per_message")} | {"test": {k: out["test"][k] for k in ("accuracy", "macro_f1", "ece")}}))
    return out


if __name__ == "__main__":
    main()

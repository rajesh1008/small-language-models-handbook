"""Chapter 18: supervised fine-tuning of Sparrow itself, the 32.3M-parameter model from Chapter 17's pilot.

Sparrow's 16K tokenizer has one special token, <|endoftext|> (ID 0), so the format is plain text:
    <|endoftext|>Message: {technician message}\nRecord: {json}<|endoftext|>
Targets are the JSON and the closing <|endoftext|>. Two runs with identical SFT settings:
    pretrained   start from the pilot's final checkpoint
    scratch      start from a random initialisation of the same architecture (what pretraining bought)
Usage: python lab_sparrow_sft.py pretrained|scratch [--steps 400]
Appends to results-sparrow-sft.jsonl; per-item outputs in items-sparrow-RUN.jsonl.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tokenizers import Tokenizer  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import FIELDS, parse_record, score  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.posttrain.sft import load_jsonl  # noqa: E402

EOT, IGNORE = 0, -100
PILOT = ROOT / "labs/ch17-pretraining-sparrow/runs/pilot-30m"


def render(tok, msg, rec=None, T=256):
    head = [EOT] + tok.encode(f"Message: {msg}\nRecord:").ids
    if rec is None:
        return head[-T:]
    body = tok.encode(" " + rec).ids + [EOT]
    ids, labels = (head + body)[:T], ([IGNORE] * len(head) + body)[:T]
    return ids, labels


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "2"))); torch.manual_seed(0)
    st = torch.load(PILOT / json.loads((PILOT / "LATEST").read_text())["path"], weights_only=False)
    cfg = SparrowConfig(**st["config"])
    m = Sparrow(cfg)
    if a.run == "pretrained":
        m.load_state_dict(st["model"])
    tok = Tokenizer.from_file(str(ROOT / "labs/ch14-training-a-tokenizer/tok-bpe-16384.json"))
    tr = [render(tok, e["messages"][1]["content"], e["messages"][2]["content"]) for e in load_jsonl(HERE / "sft-train.jsonl")]
    va = [render(tok, e["messages"][1]["content"], e["messages"][2]["content"]) for e in load_jsonl(HERE / "sft-val.jsonl")]

    def batch(ex):
        n = max(len(i) for i, _ in ex)
        x = torch.full((len(ex), n), EOT); y = torch.full((len(ex), n), IGNORE)
        for k, (i, l) in enumerate(ex):
            x[k, :len(i)] = torch.tensor(i); y[k, :len(l)] = torch.tensor(l)
        return x, y

    def loss_of(x, y):
        logits, _ = m(x)
        return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1), ignore_index=IGNORE)

    @torch.no_grad()
    def val():
        m.eval(); x, y = batch(va); return round(float(loss_of(x, y)), 4)

    lr, warm, bs = 3e-4, 30, 16
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    order, pos, rng, log, t0 = list(range(len(tr))), 0, random.Random(0), [], time.time()
    rng.shuffle(order)
    log.append({"step": 0, "val_loss": val()})
    for step in range(1, a.steps + 1):
        ex = []
        for _ in range(bs):
            if pos == len(order):
                rng.shuffle(order); pos = 0
            ex.append(tr[order[pos]]); pos += 1
        for g in opt.param_groups:
            g["lr"] = lr * min(1, step / warm) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        m.train(); x, y = batch(ex); loss = loss_of(x, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if step % 50 == 0:
            log.append({"step": step, "loss": round(float(loss.detach()), 4), "val_loss": val(), "seconds": round(time.time() - t0)})
            print(json.dumps(log[-1]), flush=True)
    m.eval(); rows = []
    for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test"):
        ids = torch.tensor([render(tok, it.input)])
        out = []
        with torch.no_grad():
            for _ in range(60):
                logits, _ = m(ids[:, -cfg.context_length:])
                nxt = int(logits[0, -1].argmax())
                if nxt == EOT:
                    break
                out.append(nxt); ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
        text = tok.decode(out)
        rec = parse_record(text); det = score(rec, it.truth)
        rows.append({"id": it.id, "output": text, "stopped": len(out) < 60, "valid": rec is not None,
                     "score": float(all(det.values())), "details": det})
    n = len(rows)
    res = {"run": a.run, "steps": a.steps, "train_seconds": round(time.time() - t0), "pilot_step": st["step"],
           "val_start": log[0]["val_loss"], "val_end": log[-1]["val_loss"],
           "complete": round(sum(r["score"] for r in rows) / n, 3), "valid_json": round(sum(r["valid"] for r in rows) / n, 3),
           "stopped": round(sum(r["stopped"] for r in rows) / n, 3),
           "fields": {f: round(sum(r["details"][f] for r in rows) / n, 3) for f in FIELDS}, "log": log}
    (HERE / f"items-sparrow-{a.run}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with open(HERE / "results-sparrow-sft.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "log"}))


if __name__ == "__main__":
    main()

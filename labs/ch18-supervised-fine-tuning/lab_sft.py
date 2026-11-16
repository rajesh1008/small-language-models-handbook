"""Chapter 18 labs: fine-tune SmolLM2-135M (base) on Fieldnote extraction.

Usage: python lab_sft.py RUN [--steps N]
  RUN = masked      the recipe: ChatML, loss on assistant tokens and <|im_end|> only
        unmasked    Lab 18's failure: loss on every token, prompts included
        noend       Lab 18b's failure: assistant targets without <|im_end|>
        replay      masked, plus 25% of each batch from FineWeb-Edu text (the forgetting guard)
        base        no training: the base model with the same prompt (the starting point)
During training: validation loss on assistant tokens, held-out web bits per byte (forgetting).
After training: extraction on evalsets/extract-v1 test (62 items): complete-record rate, per-field accuracy,
how many replies stopped, mean generated tokens. Writes runs/RUN.jsonl and appends results-sft.jsonl.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import FIELDS, parse_record, score  # noqa: E402
from sparrow.posttrain.sft import (IGNORE, SFTConfig, generate, load_jsonl, render, target_loss,  # noqa: E402
                                   train)

MODEL = os.environ.get("SFT_MODEL", "HuggingFaceTB/SmolLM2-135M")
PARQUET = ROOT / "labs/ch17-pretraining-sparrow/data/fineweb-edu-000_00000.parquet"
SYSTEM = load_jsonl(HERE / "sft-train.jsonl")[0]["messages"][0]["content"]


def web_texts(row_group, n, chars):
    t = pq.ParquetFile(PARQUET).read_row_group(row_group, columns=["text"]).column("text").to_pylist()
    return [x[:chars] for x in t[:n]]


@torch.no_grad()
def bpb(model, tok, texts):
    """Bits per UTF-8 byte of held-out web text: the forgetting instrument."""
    model.eval()
    nats = nbytes = 0.0
    for t in texts:
        ids = torch.tensor([tok.encode(t)[:512]])
        out = model(input_ids=ids, labels=ids)
        nats += float(out.loss) * (ids.shape[1] - 1)
        nbytes += len(tok.decode(ids[0, 1:]).encode())
    return nats / math.log(2) / nbytes


def to_split(src, dst):
    """Lab 18d: replace "minutes" with the duration as written, "hours" and "mins", so the model copies and code adds.
    The split follows how the message wrote it: "145 minutes" -> 0 and 145; "2h25" or "2 hours 25 minutes" -> 2 and 25;
    "2.5 hours" -> 2 and 30."""
    style = {json.loads(l)["text"]: json.loads(l)["dur_style"] for l in (HERE / "generated.jsonl").read_text().splitlines()}
    out = []
    for e in load_jsonl(src):
        rec = json.loads(e["messages"][2]["content"])
        m = rec.pop("minutes")
        h, r = (0, m) if style[e["messages"][1]["content"]] == "minutes" else divmod(m, 60)
        rec = {**rec, "hours": h, "mins": r}
        msgs = [dict(x) for x in e["messages"]]
        msgs[0]["content"] = SPLIT_SYSTEM
        msgs[2]["content"] = json.dumps(rec)
        out.append({**e, "messages": msgs})
    Path(dst).write_text("".join(json.dumps(x) + "\n" for x in out))


SPLIT_SYSTEM = ("Extract the job record from the technician's message. Reply with JSON only, with the keys "
                "equipment, depot, fault_code, part, hours and mins: the time on site as the message writes it, "
                "whole hours and remaining minutes (both integers).")


def extraction(model, tok, items, stop_id, split=False):
    rows = []
    for it in items:
        msgs = [{"role": "system", "content": SPLIT_SYSTEM if split else SYSTEM}, {"role": "user", "content": it.input}]
        t0 = time.time()
        text, stopped = generate(model, tok, msgs, max_new=72, stop_id=stop_id)
        rec = parse_record(text)
        if split and rec is not None:            # code does the arithmetic
            try:
                rec["minutes"] = int(rec.get("hours", 0)) * 60 + int(rec.get("mins", 0))
            except (TypeError, ValueError):
                rec["minutes"] = None
        det = score(rec, it.truth)
        rows.append({"id": it.id, "output": text, "stopped": stopped, "valid": rec is not None,
                     "score": float(all(det.values())), "details": det, "tokens": len(tok.encode(text)),
                     "seconds": round(time.time() - t0, 2)})
    n = len(rows)
    return rows, {"complete": round(sum(r["score"] for r in rows) / n, 3),
                  "valid_json": round(sum(r["valid"] for r in rows) / n, 3),
                  "stopped": round(sum(r["stopped"] for r in rows) / n, 3),
                  "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
                  "fields": {f: round(sum(r["details"][f] for r in rows) / n, 3) for f in FIELDS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--train-n", type=int, default=None, help="use only the first N training examples")
    ap.add_argument("--name", default=None, help="run name, default RUN")
    ap.add_argument("--train-file", default=None, help="train on this JSONL instead (Chapter 21: teacher labels)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "6")))
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.gradient_checkpointing_enable()   # recompute block activations in backward: about 1 GB less at batch 8
    model.config.use_cache = False
    stop_id = tok.convert_tokens_to_ids("<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if a.run == "split":
        to_split(HERE / "sft-train.jsonl", HERE / "sft-train-split.jsonl"); to_split(HERE / "sft-val.jsonl", HERE / "sft-val-split.jsonl")
    sfx = "-split" if a.run == "split" else ""
    mask = "none" if a.run == "unmasked" else "assistant"
    end = a.run != "noend"
    train_ex = [render(e["messages"], tok, mask=mask, end_token=end) for e in load_jsonl(a.train_file or HERE / f"sft-train{sfx}.jsonl")][:a.train_n]
    name = a.name or a.run
    val_ex = [render(e["messages"], tok) for e in load_jsonl(HERE / f"sft-val{sfx}.jsonl")]   # always scored on assistant tokens
    web = web_texts(725, 32, 2000)
    replay = None
    if a.run == "replay":
        replay = []
        for t in web_texts(0, 2000, 1200):
            ids = tok.encode(t)[:256]
            replay.append((ids, list(ids)))
    frac_target = sum(sum(l != IGNORE for l in lab) for _, lab in train_ex) / sum(len(i) for i, _ in train_ex)
    (HERE / "runs").mkdir(exist_ok=True)
    log = HERE / "runs" / f"{name}.jsonl"
    log.unlink(missing_ok=True)
    ev = lambda m: {"val_loss": round(target_loss(m, val_ex, pad_id), 4), "bpb_web": round(bpb(m, tok, web), 4)}  # noqa: E731
    t0 = time.time()
    if a.run == "base":
        rows = [{"step": 0, **ev(model)}]
    else:
        rows = train(model, train_ex, SFTConfig(steps=a.steps, batch_size=8, lr=5e-5, warmup=20, eval_every=50, log=str(log)),
                     pad_id, evaluate=ev, replay=replay, replay_frac=0.25 if replay else 0.0)
    train_s = time.time() - t0
    (HERE / f"results-curve-{name}.json").write_text(json.dumps(rows, indent=1))
    if name in ("masked", "replay"):          # kept for the off-task test and the GGUF export (not committed)
        model.save_pretrained(HERE / "runs" / f"{name}-model"); tok.save_pretrained(HERE / "runs" / f"{name}-model")
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    model.config.use_cache = True
    per_item, summ = extraction(model, tok, items, stop_id, split=a.run == "split")
    (HERE / f"items-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_item))
    out = {"run": name, "model": MODEL, "steps": 0 if a.run == "base" else a.steps, "train_examples": len(train_ex),
           "target_fraction": round(frac_target, 3), "train_seconds": round(train_s), "start": rows[0], "end": rows[-1], **summ}
    with open(HERE / "results-sft.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()

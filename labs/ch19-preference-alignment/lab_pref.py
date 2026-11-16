"""Chapter 19 labs: preference optimisation of the Chapter 18 extractor (SmolLM2-135M, masked SFT).

The behaviour to fix: the SFT model was trained only on job reports, so it answers every message with a
filled-in record, inventing equipment, codes and minutes for "Running late" or "Who's on call?". The preferred
reply to a message without a completed job is the all-null record.

  python lab_pref.py mine
      Run the SFT model on 295 off-task training messages and 300 training job reports (on-policy replies).
      Off-task pair:  chosen = null record,  rejected = the SFT model's own reply.
      Report pair:    chosen = the gold record, rejected = the model's reply if wrong, else the null record
                      (so the data also says "a real report deserves a record").
      Writes pref-pairs.jsonl, results-mine.json.
  python lab_pref.py train METHOD [--data mixed|offtask] [--beta B] [--lr LR] [--steps N] [--ref sft|base|none] [--name]
      METHOD = dpo | simpo | orpo | kto. --data offtask is Lab 19's failure (no report pairs).
      Scores: extraction test (62 items, complete-record rate), off-task test (60 messages: abstain = all-null,
      fabricated = any field filled), web bits per byte. Appends results-pref.jsonl.
"""
import argparse, json, os, random, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(CH18))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import FIELDS, parse_record  # noqa: E402
from sparrow.posttrain.dpo import PrefConfig, pair_examples, train_pref  # noqa: E402
from sparrow.posttrain.sft import generate, load_jsonl  # noqa: E402
from lab_sft import SYSTEM, bpb, extraction, web_texts  # noqa: E402

SFT = CH18 / "runs" / "masked-model"
NULL = json.dumps({f: None for f in FIELDS})


def msgs(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def is_null(rec):
    return rec is not None and all(rec.get(f) in (None, "", "null") for f in FIELDS)


def off_task(model, tok, stop, items):
    rows = []
    for it in items:
        text, stopped = generate(model, tok, msgs(it["text"]), 72, stop)
        rec = parse_record(text)
        rows.append({"text": it["text"], "kind": it["kind"], "reply": text, "abstain": is_null(rec),
                     "fabricated": rec is not None and not is_null(rec)})
    n = len(rows)
    return rows, {"abstain": round(sum(r["abstain"] for r in rows) / n, 3),
                  "fabricated": round(sum(r["fabricated"] for r in rows) / n, 3)}


def mine(tok, model, stop):
    rng = random.Random(19)
    off = load_jsonl(HERE / "offtask-train.jsonl")
    reports = rng.sample(load_jsonl(CH18 / "sft-train.jsonl"), 300)
    pairs, st = [], {"offtask": 0, "offtask_already_null": 0, "report": 0, "report_wrong": 0}
    t0 = time.time()
    for it in off:
        text, _ = generate(model, tok, msgs(it["text"]), 72, stop)
        if is_null(parse_record(text)):
            st["offtask_already_null"] += 1; continue
        pairs.append({"type": "offtask", "kind": it["kind"], "prompt": it["text"], "chosen": NULL, "rejected": text}); st["offtask"] += 1
    for e in reports:
        gold = e["messages"][2]["content"]
        text, _ = generate(model, tok, e["messages"][:2], 72, stop)
        wrong = parse_record(text) != json.loads(gold)
        st["report_wrong"] += wrong
        pairs.append({"type": "report", "prompt": e["messages"][1]["content"], "chosen": gold,
                      "rejected": text if wrong else NULL}); st["report"] += 1
    st["seconds"] = round(time.time() - t0)
    (HERE / "pref-pairs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    (HERE / "results-mine.json").write_text(json.dumps(st, indent=1))
    print(st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("method", nargs="?", default="dpo")
    ap.add_argument("--data", default="mixed"); ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--lr", type=float, default=5e-6); ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--ref", default="sft"); ap.add_argument("--sft-weight", type=float, default=0.0); ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(SFT)
    model = AutoModelForCausalLM.from_pretrained(SFT, torch_dtype=torch.float32)
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if a.cmd == "mine":
        return mine(tok, model.eval(), stop)
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    off_test = load_jsonl(HERE / "offtask-test.jsonl")
    web = web_texts(725, 32, 2000)
    if a.cmd == "sft":                                   # the starting point, scored the same way
        ex_rows, ex = extraction(model.eval(), tok, items, stop); ot_rows, ot = off_task(model, tok, stop, off_test)
        (HERE / "items-sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ex_rows + ot_rows))
        out = {"run": "sft", "method": "none", **ex, **ot, "bpb_web": round(bpb(model, tok, web), 4)}
        with open(HERE / "results-pref.jsonl", "a") as f:
            f.write(json.dumps(out) + "\n")
        return print(out)
    pairs = [p for p in load_jsonl(HERE / "pref-pairs.jsonl") if a.data == "mixed" or p["type"] == "offtask"]
    rng = random.Random(0); rng.shuffle(pairs)
    val, train = pairs[:40], pairs[40:]
    enc = lambda ps: [pair_examples(msgs(p["prompt"]), p["chosen"], p["rejected"], tok) for p in ps]  # noqa: E731
    beta = a.beta if a.beta is not None else {"dpo": 0.1, "kto": 0.1, "simpo": 2.0, "orpo": 0.1}[a.method]
    name = a.name or f"{a.method}-{a.data}"
    ref = None
    if a.method in ("dpo", "kto") and a.ref != "none":
        src = "HuggingFaceTB/SmolLM2-135M" if a.ref == "base" else SFT     # --ref base: the wrong reference (Exercise 3)
        ref = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
    model.gradient_checkpointing_enable(); model.config.use_cache = False
    (HERE / "runs").mkdir(exist_ok=True); log = HERE / "runs" / f"{name}.jsonl"; log.unlink(missing_ok=True)
    vex = enc(val)
    from sparrow.posttrain.dpo import seq_logps
    from sparrow.posttrain.sft import collate

    @torch.no_grad()
    def ev(m):
        m.eval(); acc = lc = lr_ = 0.0
        for i in range(0, len(vex), 8):
            b = vex[i:i + 8]
            x, y, att = collate([c for c, _ in b] + [r for _, r in b], pad)
            lp, n = seq_logps(m, x, y, att)
            k = len(b); ac, ar = lp[:k] / n[:k], lp[k:] / n[k:]
            acc += float((ac > ar).sum()); lc += float(ac.sum()); lr_ += float(ar.sum())
        return {"val_pair_acc": round(acc / len(vex), 3), "val_logp_chosen": round(lc / len(vex), 4),
                "val_logp_rejected": round(lr_ / len(vex), 4)}
    cfg = PrefConfig(method=a.method, beta=beta, lr=a.lr, sft_weight=a.sft_weight, steps=a.steps, batch_size=8, eval_every=25, log=str(log))
    t0 = time.time()
    rows = train_pref(model, ref, enc(train), cfg, pad, evaluate=ev)
    secs = round(time.time() - t0)
    model.eval(); model.config.use_cache = True
    ex_rows, ex = extraction(model, tok, items, stop)
    ot_rows, ot = off_task(model, tok, stop, off_test)
    # development check on the 40 held-out pairs: does greedy output equal the chosen reply? (used to pick settings;
    # the test sets are not)
    dev = sum(parse_record(generate(model, tok, msgs(p["prompt"]), 72, stop)[0]) == json.loads(p["chosen"]) for p in val)
    out = {"run": name, "dev_exact": round(dev / len(val), 3), "sft_weight": a.sft_weight, "method": a.method, "data": a.data, "beta": beta, "lr": a.lr, "steps": a.steps,
           "pairs": len(train), "train_seconds": secs, **ex, **ot, "bpb_web": round(bpb(model, tok, web), 4),
           "end": rows[-1]}
    (HERE / f"results-curve-{name}.json").write_text(json.dumps(rows, indent=1))
    (HERE / f"items-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ex_rows + ot_rows))
    with open(HERE / "results-pref.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "end"}))
    if os.environ.get("SAVE"):
        model.save_pretrained(HERE / "runs" / f"{name}-model"); tok.save_pretrained(HERE / "runs" / f"{name}-model")


if __name__ == "__main__":
    main()

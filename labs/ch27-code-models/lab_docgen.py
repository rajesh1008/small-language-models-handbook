"""Lab 27b: documentation coverage from a small local model on a frozen function set.

Uses SmolLM2-135M-Instruct by default. Does not invent coverage. Writes results-docgen.json.
"""
from __future__ import annotations

import argparse, json, os, re, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
FUNCS = [
    {"id": "add", "code": "def add(a, b):\n    return a + b\n", "must": ["add", "sum", "return"]},
    {"id": "hours_mins", "code": "def minutes_to_hours_mins(m):\n    return divmod(int(m), 60)\n", "must": ["minute", "hour", "60"]},
    {"id": "parse", "code": "def parse_record(text):\n    return json.loads(text)\n", "must": ["json", "parse", "record"]},
    {"id": "clip", "code": "def clip(x, lo, hi):\n    return min(max(x, lo), hi)\n", "must": ["clip", "min", "max"]},
    {"id": "sha", "code": "def file_sha256(path):\n    return hashlib.sha256(path.read_bytes()).hexdigest()\n", "must": ["sha", "hash", "file"]},
    {"id": "peak", "code": "def peak_rss_gb():\n    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2\n", "must": ["rss", "memory", "peak"]},
    {"id": "valid_aa", "code": "def is_legal_sequence(text):\n    return set(text) <= set('ACDEFGHIKLMNPQRSTVWY')\n", "must": ["amino", "letter", "sequence"]},
    {"id": "stop", "code": "def stopped(ids, stop_id):\n    return stop_id in ids\n", "must": ["stop", "token", "id"]},
]


def generate(model, tok, code, max_new=80):
    prompt = ("Write a one- or two-sentence docstring for this Python function. "
              "Mention what it does. Reply with the docstring only.\n\n" + code)
    if getattr(tok, "chat_template", None):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    else:
        text = prompt
    ids = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    t0 = time.time()
    rows = []
    for fn in FUNCS:
        doc = generate(model, tok, fn["code"])
        low = doc.lower()
        hits = [w for w in fn["must"] if w.lower() in low]
        rows.append({"id": fn["id"], "doc": doc, "must": fn["must"], "hits": hits,
                     "coverage": round(len(hits) / len(fn["must"]), 3)})
    n = len(rows)
    report = {
        "model": args.model,
        "n": n,
        "mean_coverage": round(sum(r["coverage"] for r in rows) / n, 3),
        "perfect": sum(r["coverage"] == 1 for r in rows),
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
        "note": "Lexical coverage of a frozen 8-function set. Not a human doc-quality rating.",
    }
    dest = HERE / "results-docgen.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("model", "n", "mean_coverage", "perfect", "seconds")}, indent=2))


if __name__ == "__main__":
    main()

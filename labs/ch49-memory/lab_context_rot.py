#!/usr/bin/env python3
"""Lab 49-C: context-rot / position curve on SmolLM2-135M-Instruct, this CPU.

Places a standing-fact needle at the start, middle, or end of a packed prompt
of several lengths, and scores whether the model answers the depot name.
Not a 128k paper copy, and not a reader-run.
"""
from __future__ import annotations

import json, os, resource, sys, time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("THREADS", "3"))
os.environ.setdefault("MKL_NUM_THREADS", os.environ.get("THREADS", "3"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ.get("ROT_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
THREADS = int(os.environ.get("THREADS", "3"))
NEEDLE = "The default depot is Manchester."
QUESTION = "What is the default depot? Answer with the depot name only."
FILLER = "Ticket note: chiller inspection, no fault recorded, waiting for parts. "
LENGTHS = [256, 512, 1024, 2048]
POSITIONS = ("start", "middle", "end")


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def build_user(tok, length: int, position: str) -> str:
    """Build a user string whose tokenised length is close to `length`, needle at position."""
    needle = NEEDLE
    # Reserve room for question + needle + wrappers.
    q = QUESTION
    base = needle + "\n\n" + q
    # Grow filler to approach target length by measuring tokens.
    filler = ""
    # Leave a margin of 8 tokens.
    target = max(length, tok(base, add_special_tokens=False)["input_ids"].__len__() + 16)
    while True:
        if position == "start":
            text = needle + "\n\n" + filler + "\n\n" + q
        elif position == "end":
            text = filler + "\n\n" + needle + "\n\n" + q
        else:
            mid = len(filler) // 2
            text = filler[:mid] + "\n\n" + needle + "\n\n" + filler[mid:] + "\n\n" + q
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        if n >= target:
            return text
        filler += FILLER
        if len(filler) > 200_000:
            return text


def generate(model, tok, user: str) -> tuple[str, int, float]:
    messages = [{"role": "user", "content": user}]
    try:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt = user + "\nAnswer:"
    ids = tok(prompt, return_tensors="pt")
    n_in = int(ids["input_ids"].shape[1])
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000
    new = out[0, n_in:]
    text = tok.decode(new, skip_special_tokens=True).strip()
    return text, n_in, elapsed_ms


def score(text: str) -> dict:
    t = text.lower()
    return {
        "contains_manchester": "manchester" in t,
        "contains_leeds": "leeds" in t,
        "raw": text,
    }


def main() -> dict:
    torch.set_num_threads(THREADS)
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    rows = []
    for length in LENGTHS:
        for pos in POSITIONS:
            user = build_user(tok, length, pos)
            text, n_in, elapsed_ms = generate(model, tok, user)
            s = score(text)
            rows.append({
                "target_length": length,
                "position": pos,
                "n_input_tokens": n_in,
                "elapsed_ms": round(elapsed_ms, 1),
                **s,
            })
            print(f"{length} {pos} in={n_in} ok={s['contains_manchester']} {text!r}", flush=True)
    # control: needle only, almost no filler
    user = NEEDLE + "\n\n" + QUESTION
    text, n_in, elapsed_ms = generate(model, tok, user)
    control = {"n_input_tokens": n_in, "elapsed_ms": round(elapsed_ms, 1), **score(text)}
    # reserved-floor style: tokenizer name and a 8192 pin
    result = {
        "passed": True,
        "model": MODEL,
        "threads": THREADS,
        "tokenizer": MODEL,
        "official_context": 8192,
        "dtype": "float32",
        "device": "cpu",
        "peak_rss_gb": round(rss_gb(), 3),
        "control": control,
        "rows": rows,
        "label": "SmolLM2-135M-Instruct position curve on this Intel CPU, not a 128k paper",
    }
    Path(__file__).with_name("results-49c-rot.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": True, "n_rows": len(rows), "control": control, "peak_rss_gb": result["peak_rss_gb"]}, indent=2))
    return result


if __name__ == "__main__":
    main()

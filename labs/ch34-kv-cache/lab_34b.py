"""Lab 34b: a short needle-in-a-haystack protocol on the masked 135M extractor.

Six haystack lengths, two needles, 16-bit generate (greedy). Does not invent a
long-context 4-bit-cache needle rate. Writes results-34b.json.
"""
from __future__ import annotations

import json, os, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
CH18 = HERE.parents[1] / "labs/ch18-supervised-fine-tuning"
MODEL = CH18 / "runs/masked-model"
FILLER = ("The technician checked the landing doors and noted the usual weekday traffic. ") * 80
NEEDLES = [
    ("The depot code is HARROW.", "HARROW"),
    ("The fault code is E12.", "E12"),
]


@torch.no_grad()
def ask(model, tok, prompt, stop, max_new=16):
    ids = tok(prompt, return_tensors="pt")
    out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                         eos_token_id=stop, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    stop = tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id
    lengths = [64, 128, 256, 512]
    t0 = time.time()
    rows = []
    for n_tok in lengths:
        fill = tok.decode(tok.encode(FILLER, add_special_tokens=False)[: max(n_tok - 16, 8)],
                          skip_special_tokens=True)
        for needle, ans in NEEDLES:
            prompt = f"{fill}\n{needle}\n{fill}\nQuestion: repeat the code mentioned above. Answer with just the code."
            out = ask(model, tok, prompt, stop)
            hit = ans.lower() in out.lower()
            rows.append({"haystack_target_tokens": n_tok, "needle": ans, "output": out, "hit": hit,
                         "prompt_tokens": len(tok.encode(prompt, add_special_tokens=False))})
    n = len(rows)
    report = {
        "model": str(MODEL),
        "n": n,
        "hit_rate": round(sum(r["hit"] for r in rows) / n, 3),
        "by_length": {
            str(L): round(sum(r["hit"] for r in rows if r["haystack_target_tokens"] == L) / max(sum(1 for r in rows if r["haystack_target_tokens"] == L), 1), 3)
            for L in lengths
        },
        "seconds": round(time.time() - t0, 1),
        "rows": rows,
        "note": "16-bit greedy needle protocol on short haystacks. Not a 4-bit-cache result, not a 100k-token result.",
    }
    dest = HERE / "results-34b.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()

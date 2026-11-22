"""Lab 28c: token counts and a coarse task look on a frozen English/Hindi ticket set.

Uses the Chapter 18 masked 135M extractor and its English system prompt, so a
drop on Hindi is expected and is the point. Writes results-bilingual.json.
No translation-quality claim beyond these computational rates.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.append(str(CH18))
from fieldnote.messages import parse_record  # noqa: E402
from sparrow.posttrain.sft import load_jsonl, prompt_ids  # noqa: E402

SYSTEM = load_jsonl(CH18 / "sft-train.jsonl")[0]["messages"][0]["content"]
TICKETS = HERE / "bilingual-tickets.jsonl"


@torch.no_grad()
def generate(model, tok, text, stop_id, max_new=72):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    ids = torch.tensor([prompt_ids(msgs, tok)])
    out = model.generate(ids, max_new_tokens=max_new, do_sample=False, eos_token_id=stop_id,
                         pad_token_id=tok.eos_token_id)
    new = out[0, ids.shape[1]:].tolist()
    stopped = stop_id in new
    if stopped:
        new = new[:new.index(stop_id)]
    return tok.decode(new, skip_special_tokens=False), stopped, ids.shape[1], len(new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(CH18 / "runs/masked-model"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    items = [json.loads(l) for l in TICKETS.read_text().splitlines() if l.strip()]
    t0 = time.time()
    rows = []
    for it in items:
        prompt_tokens = len(tok.encode(it["input"], add_special_tokens=False))
        text, stopped, in_len, n_new = generate(model, tok, it["input"], stop)
        rec = parse_record(text)
        rows.append({
            "id": it["id"], "lang": it["lang"], "input_tokens": prompt_tokens,
            "prompt_ids_len": in_len, "new_tokens": n_new, "stopped": stopped,
            "valid_json": rec is not None, "output": text,
        })
    by = {}
    for lang in ("en", "hi"):
        sub = [r for r in rows if r["lang"] == lang]
        n = max(len(sub), 1)
        by[lang] = {
            "n": len(sub),
            "mean_input_tokens": round(sum(r["input_tokens"] for r in sub) / n, 1),
            "mean_new_tokens": round(sum(r["new_tokens"] for r in sub) / n, 1),
            "valid_json": round(sum(r["valid_json"] for r in sub) / n, 3),
            "stopped": round(sum(r["stopped"] for r in sub) / n, 3),
        }
    report = {
        "model": args.model,
        "seconds": round(time.time() - t0, 1),
        "by_lang": by,
        "rows": rows,
        "note": "Frozen 12-ticket English/Hindi set. The extractor was trained on English tickets. Computational rates only.",
    }
    dest = HERE / "results-bilingual.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"seconds": report["seconds"], "by_lang": by}, indent=2))


if __name__ == "__main__":
    main()

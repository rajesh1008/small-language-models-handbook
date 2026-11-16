"""Lab 25a: free decoding against grammar-constrained decoding on the Fieldnote extraction test set.

The same model, the same prompt (Chapter 18's ChatML prompt and system message), the same 62 test messages from
evalsets/extract-v1; once with plain greedy decoding, once with the record grammar in constrained_json.py.
Reports valid JSON, complete-record rate, per-field accuracy, finished records, seconds per message and candidate
tokens tested per generated token.

    python3 lab_constrained.py --name base     --model HuggingFaceTB/SmolLM2-135M
    python3 lab_constrained.py --name masked   --model ../ch18-supervised-fine-tuning/runs/masked-model
    python3 lab_constrained.py --name dpo-5e6  --model ../ch19-preference-alignment/runs/dpo-5e6-model
Appends results-constrained.jsonl; per-message rows go to runs/NAME-{free,constrained}.jsonl.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from constrained_json import FIELDNOTE, Matcher, hf_constrained_extract  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import FIELDS, parse_record, score  # noqa: E402
from sparrow.posttrain.sft import generate, load_jsonl, prompt_ids  # noqa: E402

SYSTEM = load_jsonl(ROOT / "labs/ch18-supervised-fine-tuning/sft-train.jsonl")[0]["messages"][0]["content"]


def summarise(rows):
    n = len(rows)
    return {"complete": round(sum(r["score"] for r in rows) / n, 3),
            "valid_json": round(sum(r["valid"] for r in rows) / n, 3),
            "finished": round(sum(r["finished"] for r in rows) / n, 3),
            "fields": {f: round(sum(r["details"][f] for r in rows) / n, 3) for f in FIELDS},
            "sec_per_msg": round(sum(r["seconds"] for r in rows) / n, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    items = items[:a.limit] if a.limit else items
    (HERE / "runs").mkdir(exist_ok=True)
    out = {"name": a.name, "model": a.model, "items": len(items)}
    for mode in ("free", "constrained"):
        rows, checked, gen_tokens = [], 0, 0
        for it in items:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": it.input}]
            t0 = time.time()
            if mode == "free":
                text, finished = generate(model, tok, msgs, max_new=72, stop_id=stop)
            else:
                text, finished, c = hf_constrained_extract(model, tok, matcher=Matcher(FIELDNOTE), max_new=72,
                                                           prompt_ids=prompt_ids(msgs, tok))
                checked += c
                gen_tokens += len(tok.encode(text))
            rec = parse_record(text)
            det = score(rec, it.truth)
            rows.append({"id": it.id, "output": text, "finished": bool(finished), "valid": rec is not None,
                         "score": float(all(det.values())), "details": det, "seconds": round(time.time() - t0, 3)})
        (HERE / "runs" / f"{a.name}-{mode}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        out[mode] = summarise(rows)
        if mode == "constrained":
            out[mode]["candidates_per_token"] = round(checked / max(gen_tokens, 1), 2)
        print(mode, json.dumps(out[mode]), flush=True)
    with open(HERE / "results-constrained.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

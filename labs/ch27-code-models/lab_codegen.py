"""Lab 27a runner. Draws n samples from a local model when asked; dry-run checks gold solutions.

Do not invent pass@k. Default is --dry-run, which uses no model.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from codegen_eval import is_syntax_ok, pass_at_k, run_test, summarise

ROOT = Path(__file__).resolve().parent


def extract_code(text: str) -> str:
    """Prefer a fenced python (or bare) block; otherwise return the raw text stripped."""
    fences = re.findall(r"```(?:python)?\n(.*?)```", text, flags=re.S | re.I)
    if fences:
        return fences[0].strip()
    return text.strip()


def load_tasks() -> list[dict]:
    rows = []
    for line in (ROOT / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def dry_run() -> dict:
    tasks = load_tasks()
    rows = []
    for t in tasks:
        gold = t["gold"]
        ok_syntax = is_syntax_ok(gold)
        ok_test = run_test(gold, t["test"], t["entry"])
        # leaked-answer check: the prompt must not contain the gold body after the def line
        leaked = gold.strip() in t["prompt"]
        rows.append({
            "id": t["id"],
            "gold_syntax": ok_syntax,
            "gold_passes": ok_test,
            "prompt_leaks_gold": leaked,
        })
    bad = [r["id"] for r in rows if not r["gold_syntax"] or not r["gold_passes"] or r["prompt_leaks_gold"]]
    summary = {"tasks": len(rows), "all_gold_pass": not bad, "bad": bad}
    (ROOT / "results-codegen-dryrun.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))
    if bad:
        raise SystemExit("dry-run failed")
    return summary


def sample_model(model_id: str, n: int, temperature: float = 0.8) -> dict:
    """Draw n samples per frozen task from a local Hugging Face model. Do not invent scores."""
    import os, time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tasks = load_tasks()
    per = []
    raw = []
    t0 = time.time()
    for task in tasks:
        prompt = task["prompt"]
        # Prefer a chat template when the card has one.
        if getattr(tok, "chat_template", None):
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = tok(text, return_tensors="pt")
        c = 0
        syntax = 0
        samples = []
        for i in range(n):
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    max_new_tokens=256,
                    pad_token_id=tok.pad_token_id,
                )
            gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            code = extract_code(gen)
            ok_syn = is_syntax_ok(code)
            ok = run_test(code, task["test"], task["entry"]) if ok_syn else False
            syntax += int(ok_syn)
            c += int(ok)
            samples.append({"i": i, "syntax": ok_syn, "pass": ok, "code": code, "raw": gen})
        per.append({"id": task["id"], "n": n, "c": c, "syntax": syntax})
        raw.append({"id": task["id"], "samples": samples})
    elapsed = time.time() - t0
    summary = summarise(per, ks=(1, 3, 5))
    summary.update({
        "model": model_id,
        "n": n,
        "temperature": temperature,
        "seconds": round(elapsed, 1),
        "syntax_rate": round(sum(r["syntax"] for r in per) / (n * len(per)), 4) if per else None,
    })
    out = {"summary": summary, "per_problem": per}
    (ROOT / "results-codegen.jsonl").write_text(json.dumps(out) + "\n")
    (ROOT / "results-codegen-samples.json").write_text(json.dumps(raw, indent=2)[:2_000_000])
    print(json.dumps(summary, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--model", default="", help="Local Hugging Face id; omit for the gold dry-run.")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.8)
    args = p.parse_args()
    if args.dry_run or not args.model:
        dry_run()
        return
    sample_model(args.model, args.n, args.temperature)


if __name__ == "__main__":
    main()

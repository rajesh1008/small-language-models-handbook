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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true", default=False)
    p.add_argument("--model", default="", help="Only used when sampling; omit on this box while laneD holds memory.")
    p.add_argument("-n", type=int, default=5)
    args = p.parse_args()
    if not args.model:
        dry_run()
        return
    raise SystemExit("model sampling is not started from this invocation; run later when memory is free")


if __name__ == "__main__":
    main()

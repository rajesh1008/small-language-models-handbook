#!/usr/bin/env python3
"""Build a pinned rehearsal mix of ticket lengths. This is a recipe, not a depot measurement."""
from __future__ import annotations
import argparse, json
from pathlib import Path

# A labelled recipe: 16 short clerk jobs (80 tokens of job text) and 4 long pastes (1800).
# The template of 240 tokens is added by the caller. Not a measured Depot 14 rate.
DEFAULT = {
    "name": "recipe-20-short-and-paste",
    "template_tokens": 240,
    "short_job_tokens": 80,
    "paste_job_tokens": 1800,
    "n_short": 16,
    "n_paste": 4,
    "record_tokens": 40,
    "label": "rehearsal recipe, not a measured weekday mix",
}

def expand(recipe: dict) -> list[dict]:
    rows = []
    for i in range(recipe["n_short"]):
        rows.append({
            "id": f"short-{i:02d}",
            "kind": "short",
            "prompt_tokens": recipe["template_tokens"] + recipe["short_job_tokens"],
            "max_new_tokens": recipe["record_tokens"],
        })
    for i in range(recipe["n_paste"]):
        rows.append({
            "id": f"paste-{i:02d}",
            "kind": "paste",
            "prompt_tokens": recipe["template_tokens"] + recipe["paste_job_tokens"],
            "max_new_tokens": recipe["record_tokens"],
        })
    return rows

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out", default="traffic-recipe-20.jsonl")
    args = p.parse_args(argv)
    rows = expand(DEFAULT)
    path = Path(args.out)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"recipe": DEFAULT["name"], "n": len(rows), "path": str(path), "label": DEFAULT["label"]}))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

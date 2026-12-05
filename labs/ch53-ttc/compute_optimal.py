#!/usr/bin/env python3
"""Pick a procedure row under a cost cap and a danger cap. Fixture rows are not results."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.ttc.allocate import under_cap  # noqa: E402

def load_rows(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(HERE / "fixture-rows.jsonl"))
    ap.add_argument("--cap-ms", type=float, default=4000)
    ap.add_argument("--danger-cap", type=float, default=0.0)
    args = ap.parse_args()
    rows = load_rows(Path(args.rows))
    for r in rows:
        r["danger_cap"] = args.danger_cap
    win = under_cap(rows, args.cap_ms)
    if any(r.get("fixture") for r in rows):
        print("NOTE: fixture rows; not a Fieldnote target measurement", flush=True)
    print(json.dumps(win, indent=1))

if __name__ == "__main__":
    main()

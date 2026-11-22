#!/usr/bin/env python3
"""Lab 52-A runner. Does not invent a dest score. Run only with --model when a
named local dest is available and no other heavy lab is using the box."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Named local dest; required, not inferred.")
    ap.add_argument("--catalogues", default="C4,C8,C16")
    args = ap.parse_args()
    items = [json.loads(l) for l in (HERE / "flood-items.jsonl").read_text().splitlines() if l.strip()]
    raise SystemExit(
        f"lab_tool_flood.py is wired for {len(items)} items and catalogues {args.catalogues}, "
        f"dest {args.model!r}, but the generate-dest call is not implemented in this commit. "
        f"Refuse to invent a JSON row. Run the dest measurement in a later change."
    )


if __name__ == "__main__":
    main()

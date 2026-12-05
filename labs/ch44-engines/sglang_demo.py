#!/usr/bin/env python3
"""SGLang offline entry, as a reader-run lab (Chapter 44). Same policy as vllm_offline.py."""
from __future__ import annotations
import json
from pathlib import Path

OUT = Path(__file__).with_name("results-44-sglang.json")

def main():
    out = {"ready": False, "reason": "SGLang path is reader-run; no launch on this box",
           "label": "waiting; not a target measurement"}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

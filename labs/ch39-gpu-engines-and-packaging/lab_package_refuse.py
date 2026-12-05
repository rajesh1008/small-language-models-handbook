#!/usr/bin/env python3
"""Helper test: a target package script should refuse a missing stop id. Not a 135M engine result."""
import json, tempfile
from pathlib import Path

def check(tree: Path):
    reasons = []
    if not (tree / "stop_id.txt").is_file():
        reasons.append("missing_stop_id")
    man = tree / "MANIFEST.json"
    if not man.is_file():
        reasons.append("missing_manifest")
    return reasons

def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bad = check(root)
        (root / "MANIFEST.json").write_text(json.dumps({"dest": "classA"}) + "\n")
        (root / "stop_id.txt").write_text("1\n")
        good = check(root)
    out = {
        "label": "helper test, not a target clerk-time",
        "refuse_empty_tree": bad,
        "accept_minimal_tree": good,
        "ok": bad == ["missing_stop_id", "missing_manifest"] and good == [],
    }
    dest = Path(__file__).resolve().parent / "results-39-package.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    raise SystemExit(0 if out["ok"] else 1)

if __name__ == "__main__":
    main()

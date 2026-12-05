#!/usr/bin/env python3
"""Refuse a target manifest that lacks provenance. Not a clerk-time."""
import json, sys
from pathlib import Path

NEED = ["parent_hash", "artefact_hash", "runtime_pin", "stop_id"]

def refuse(meta: dict):
    return [k for k in NEED if not meta.get(k)]

def main():
    if len(sys.argv) < 2:
        print(json.dumps({"status": "waiting", "reason": "no_manifest_path", "need": NEED}))
        return 0
    path = Path(sys.argv[1])
    if not path.is_file():
        print(json.dumps({"status": "waiting", "reason": "manifest_missing", "need": NEED}))
        return 0
    meta = json.loads(path.read_text())
    missing = refuse(meta)
    print(json.dumps({"status": "ok" if not missing else "refuse", "missing": missing}))
    return 1 if missing else 0

if __name__ == "__main__":
    raise SystemExit(main())

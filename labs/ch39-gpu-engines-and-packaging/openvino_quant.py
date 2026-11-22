#!/usr/bin/env python3
"""OpenVINO / NNCF wrapper. Waits if the toolkit is missing. No invented rates."""
import json, os, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "results-39-openvino.json"

def write(obj, code=0):
    OUT.write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))
    sys.exit(code)

def main():
    try:
        import openvino  # noqa: F401
    except Exception as e:
        write({"status": "waiting", "reason": "openvino_import_failed", "error_type": type(e).__name__})
    if os.environ.get("RUN_ENGINE") != "1":
        write({"status": "waiting", "reason": "RUN_ENGINE not set; toolkit imported but quant not started"})
    write({"status": "waiting", "reason": "quant path not run in this short job; no IR produced"})

if __name__ == "__main__":
    main()

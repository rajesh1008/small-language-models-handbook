#!/usr/bin/env python3
"""TensorRT engine build wrapper. Waits if the toolkit or GPU is missing. No invented rates."""
import json, os, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "results-39-trt.json"

def write(obj, code=0):
    OUT.write_text(json.dumps(obj, indent=2) + "\n")
    print(json.dumps(obj, indent=2))
    sys.exit(code)

def main():
    try:
        import tensorrt as trt  # noqa: F401
    except Exception as e:
        write({"status": "waiting", "reason": "tensorrt_import_failed", "error_type": type(e).__name__})
    if os.environ.get("RUN_ENGINE") != "1":
        write({"status": "waiting", "reason": "RUN_ENGINE not set; toolkit imported but build not started"})
    write({"status": "waiting", "reason": "build path not run in this short job; no target engine produced"})

if __name__ == "__main__":
    main()

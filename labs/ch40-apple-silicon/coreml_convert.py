#!/usr/bin/env python3
"""Core ML helper. On this Intel Linux box, wait. Not a Fieldnote rate."""
import json, sys
from pathlib import Path
out = {"status": "waiting", "reason": "not_apple_silicon", "note": "reader-run Labs 40-R2 and 40-R3 on a Mac; do not invent a rate"}
try:
    import coremltools  # noqa: F401
    out = {"status": "waiting", "reason": "coremltools_imported_but_this_is_not_the_dest", "note": "run Labs 40-R2 and 40-R3 on a Mac"}
except Exception as e:
    out["error_type"] = type(e).__name__
Path(__file__).resolve().parent.joinpath("results-40-coreml.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
sys.exit(0)

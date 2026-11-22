#!/usr/bin/env python3
"""MLX helper. On this Intel Linux box, wait. Not a Fieldnote rate."""
import json, sys
from pathlib import Path
out = {"status": "waiting", "reason": "not_apple_silicon", "note": "reader-run Lab 40-R1 on a Mac; do not invent a rate"}
try:
    import mlx  # noqa: F401
    out = {"status": "waiting", "reason": "mlx_imported_but_this_job_does_not_generate_on_non_dest", "note": "run Lab 40-R1 on a Mac"}
except Exception as e:
    out["error_type"] = type(e).__name__
Path(__file__).resolve().parent.joinpath("results-40-mlx.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
sys.exit(0)

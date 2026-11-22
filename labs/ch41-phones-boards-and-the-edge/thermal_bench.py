#!/usr/bin/env python3
"""Thermal log template. Waits on this Intel Linux box. Not a Fieldnote knee."""
import json, sys
from pathlib import Path
out = {
    "status": "waiting",
    "reason": "not_an_edge_dest",
    "columns": ["elapsed_s", "tickets_or_tok_s", "temperature_or_state"],
    "note": "reader-run Lab 41-R2 on a phone or board; do not invent a curve",
}
path = Path(__file__).resolve().parent / "results-41-thermal.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
sys.exit(0)

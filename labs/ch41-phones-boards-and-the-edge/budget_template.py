#!/usr/bin/env python3
"""Write a blank latency and power budget. Not a measurement."""
import json
from pathlib import Path
budget = {
    "dest": None,
    "parent_hash": None,
    "artefact_hash": None,
    "runtime_pin": None,
    "latency_ms_warm_p95": None,
    "latency_ms_cold_p95": None,
    "include": ["tokenize", "infer", "schema"],
    "power_rung": 1,
    "power_note": "vendor, not measured",
    "note": "Fill before Lab 41-R1. None of these fields is a result.",
}
path = Path(__file__).resolve().parent / "budget-41-blank.json"
path.write_text(json.dumps(budget, indent=2) + "\n")
print(json.dumps({"status": "blank_budget_written", "path": str(path)}, indent=2))

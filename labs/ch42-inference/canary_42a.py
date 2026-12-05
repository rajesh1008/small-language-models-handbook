#!/usr/bin/env python3
"""Lab 42-A canary. Arithmetic only. Not a 135M target row."""
import json
from pathlib import Path
from estimate_time import estimate

a = estimate(200, 20, 40, 50, 1200, dest="paper-form")
b = estimate(600, 20, 40, 50, 1200, dest="paper-form")
c = estimate(200, 20, 40, 50, 1200, dest="cpu-lab", dest_ttft="cpu-lab",
             dest_tpot="gpu-other", as_measurement=True)
out = {
    "label": "helper test, not a target clerk-time",
    "pass_1200_ms": a,
    "fail_600_ttft": b,
    "mixed_dests_refuses_measurement": c,
    "ok": (
        a["complete_ms"] == 1050 and a["met_budget"] is True
        and b["complete_ms"] == 1450 and b["met_budget"] is False
        and c["mixed_dests"] is True and c["as_measurement"] is False
    ),
}
path = Path(__file__).resolve().parent / "results-42-estimate.json"
path.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
raise SystemExit(0 if out["ok"] else 1)

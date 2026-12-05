#!/usr/bin/env python3
"""Lab 46-A: metrics.summarise on the baseline fixture, and one target per file."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import summarise

def main():
    here = Path(__file__).resolve().parent
    base = summarise(here / "slice-fixture-baseline.jsonl", budget_ms=1200)
    chnk = summarise(here / "slice-fixture-chunked.jsonl", budget_ms=1200)
    # Baseline: 20 tickets, 19 complete (one short miss), 14 shorts under 1200 plus 0 pastes under 1200.
    # shorts under 1200: 14 (the 1500 is complete but over budget; the 900 miss is under budget but not complete)
    assert base["n"] == 20
    assert base["complete_records"] == 19
    assert base["goodput_under_budget"] == 14
    assert chnk["complete_records"] == 19
    assert chnk["goodput_under_budget"] == 15  # the 1100 complete short is now under budget; pastes still over
    try:
        mixed = here / "slice-mixed-should-fail.jsonl"
        mixed.write_text(
            (here / "slice-fixture-baseline.jsonl").read_text()
            + (here / "slice-fixture-chunked.jsonl").read_text()
        )
        try:
            summarise(mixed, 1200)
            raise SystemExit("mixed targets should have failed")
        except ValueError as e:
            assert "exactly one target" in str(e)
        finally:
            mixed.unlink(missing_ok=True)
    finally:
        pass
    out = {"passed": True, "baseline": base, "chunked": chnk,
           "label": "fixture latencies, not a 135M target timing"}
    Path(__file__).with_name("results-46a.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

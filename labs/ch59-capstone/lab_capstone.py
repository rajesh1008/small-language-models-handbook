"""Lab 59-A: capstone deployment-note, comparison, and scorecard canaries. No generate backend."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from capstone.compare import ComparisonCard, refuse_mixed
from capstone.destnote import DestNote, require_pin
from capstone.ethics import EthicsReview
from capstone.pipeline import DeviceRecord, check_in, take_off_writes
from capstone.scorecard import Cell, Scorecard
from capstone.server import PinRefused, ready_to_serve

IST = ZoneInfo("Asia/Kolkata")
OUT = Path(__file__).resolve().parent / "lab59a.json"


def main() -> None:
    parent = "extract-v1@sha256:" + "b" * 64
    q4 = "extract-v1-q4@sha256:" + "a" * 64
    note = DestNote(
        dest=q4,
        weight_hash="a" * 64,
        parent_dest=parent,
        bits=4,
        engine="named-engine-in-dest-note",
        who_may_drain=("ops",),
        notes=["64-letter hashes are fixtures, not pulled files."],
    )
    ok_match, reason_match = require_pin(running_dest=q4, running_weight_hash="a" * 64, note=note)
    try:
        ready_to_serve(running_dest=q4, running_weight_hash="WRONG", note=note)
        mismatch = {"refused": False}
    except PinRefused as e:
        mismatch = {"refused": True, "reason": str(e)}
    try:
        same = DestNote(dest=parent, weight_hash="b" * 64, parent_dest=parent, bits=4)
        ready_to_serve(running_dest=parent, running_weight_hash="b" * 64, note=same)
        reused = {"refused": False}
    except PinRefused as e:
        reused = {"refused": True, "reason": str(e)}
    except ValueError as e:
        reused = {"refused": True, "reason": str(e)}

    cards_ok = [
        ComparisonCard("fp16 cpu", parent, "extract-v1", 0.0, True, True, "cpu",
                       complete=0.677, notes=("Lab 33-A fp16 complete, 22 Nov 2026",)),
        ComparisonCard("gptq 4-bit", q4, "extract-v1", 0.0, True, True, "cpu",
                       complete=0.129, notes=("Lab 33-A gptq complete, 22 Nov 2026",)),
    ]
    # same Q, danger, confirm, p95 grain: comparable even if target hashes differ (that is the point)
    mixed = refuse_mixed(cards_ok)
    cards_bad = [
        cards_ok[0],
        ComparisonCard("brochure", "other", "mmlu", 0.05, False, False, "gpu-brochure", complete=0.81),
    ]
    mixed_bad = refuse_mixed(cards_bad)

    dev = DeviceRecord("device-k", dest=q4, weight_hash="a" * 64, writes_enabled=True)
    drift_ok, drift_msg = check_in(dev, expected_dest=q4, expected_hash="ffff", stamp="fixture")
    take_off_writes(dev, reason="pin drift in Lab 59-A")

    ethics = EthicsReview(
        dest=q4,
        privacy_classes_named=True,
        remote_allowed_explicit=True,
        confirm_on_writes=True,
        danger_cap_zero_for_dont_file=True,
        technician_sentence_in_runbook=True,
        customer_sentence_in_runbook=True,
        scorecard_has_no_invented_rows=True,
        airplane_tested=True,
        notes=["Fixture review with all boxes ticked; a real deployment-note may still have gaps."],
    )
    ethics_empty = EthicsReview(dest=q4)

    card = Scorecard("Fieldnote capstone, Lab 59-A fixture")
    card.add(Cell("Lab 55-A wrong-route-to-door on 8 fixtures", "0/8", "measured",
                  "2026-11-22 19:44 IST (India time)", "scripted router, no generate"))
    card.add(Cell("Lab 57-B energy per token", "RESULT-PENDING", "pending",
                  note="no calibrated meter row"))
    card.add(Cell("Lab 58-B compose/cluster apply", "reader-run", "reader_run",
                  note="this box had no Docker daemon"))
    card.add(Cell("Lab 33-A gptq complete-record", "0.129", "measured",
                  "2026-11-22 20:29 IST (India time)",
                  "four-bit GPTQ on the masked 135M target; not the parent target"))

    payload = {
        "lab": "59-A",
        "stamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST (India time)"),
        "kind": "software capstone canaries; no generate backend, no four-bit serve",
        "destnote": note.to_public(),
        "pin_match": {"ok": ok_match, "reason": reason_match},
        "pin_mismatch_refused": mismatch,
        "parent_string_reused_for_q4_refused": reused,
        "comparable_fp16_vs_gptq_same_Q": mixed,
        "mixed_brochure_refusals": mixed_bad,
        "device_drift": {"ok": drift_ok, "message": drift_msg, "writes_enabled": dev.writes_enabled},
        "ethics_fixture_ready": ethics.ready,
        "ethics_empty_gaps": ethics_empty.gaps(),
        "scorecard": card.to_public(),
        "notes": [
            "Lab 33-A figures are cited as that lab's measured complete-record on this box, not as a Fieldnote production rate.",
            "Lab 59-B (serve a named four-bit target) is not this lab.",
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

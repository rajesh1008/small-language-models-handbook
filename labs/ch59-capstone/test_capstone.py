"""Chapter 59 capstone canaries."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from capstone.compare import ComparisonCard, MixedComparisonError, assert_comparable, refuse_mixed
from capstone.destnote import DestNote, load_destnote, require_pin
from capstone.ethics import EthicsReview
from capstone.pipeline import DeviceRecord, check_in, take_off_writes
from capstone.scorecard import Cell, Scorecard
from capstone.server import PinRefused, ready_to_serve


def test_destnote_refuses_empty_and_latest():
    with pytest.raises(ValueError, match="empty target"):
        DestNote(dest="", weight_hash="abc")
    with pytest.raises(ValueError, match="floating"):
        DestNote(dest="extract-v1:latest", weight_hash="abc")
    with pytest.raises(ValueError, match="confirm_on_writes"):
        DestNote(dest="extract-v1@sha256:aaa", weight_hash="aaa", confirm_on_writes=False)


def test_destnote_roundtrip(tmp_path):
    note = DestNote(
        dest="extract-v1-q4@sha256:" + "a" * 64,
        weight_hash="a" * 64,
        parent_dest="extract-v1@sha256:" + "b" * 64,
        bits=4,
        engine="llama.cpp",
        who_may_drain=("ops",),
    )
    path = tmp_path / "dest.json"
    note.write(path)
    got = load_destnote(path)
    assert got.dest == note.dest and got.bits == 4 and got.confirm_on_writes


def test_require_pin_and_ready_to_serve():
    note = DestNote(dest="q4-dest", weight_hash="h1", parent_dest="fp16-dest", bits=4)
    ok, _ = require_pin(running_dest="q4-dest", running_weight_hash="h1", note=note)
    assert ok
    assert ready_to_serve(running_dest="q4-dest", running_weight_hash="h1", note=note)["ready"]
    with pytest.raises(PinRefused, match="weight hash"):
        ready_to_serve(running_dest="q4-dest", running_weight_hash="other", note=note)
    same = DestNote(dest="same", weight_hash="h", parent_dest="same", bits=4)
    with pytest.raises(PinRefused, match="new target"):
        ready_to_serve(running_dest="same", running_weight_hash="h", note=same)


def test_refuse_mixed_q_and_p95_grain():
    a = ComparisonCard("cpu", "d1", "extract-v1", 0.0, True, True, "cpu", complete=0.677)
    b = ComparisonCard("gpu", "d2", "mmlu", 0.0, True, True, "gpu", complete=0.8)
    reasons = refuse_mixed([a, b])
    assert any("mixed Q" in r for r in reasons)
    c = ComparisonCard("cpu2", "d3", "extract-v1", 0.0, True, False, "cpu", p95_ms=800)
    assert any("confirm age" in r for r in refuse_mixed([a, c]))
    with pytest.raises(MixedComparisonError):
        assert_comparable([a, b])


def test_refuse_assumed_complete_as_measured():
    a = ComparisonCard("x", "d", "extract-v1", 0.0, True, True, "cpu", complete=0.9, assumed=True)
    b = ComparisonCard("y", "e", "extract-v1", 0.0, True, True, "cpu", complete=0.8)
    assert any("assumed" in r for r in refuse_mixed([a, b]))


def test_device_check_in_and_take_off():
    d = DeviceRecord("k", dest="p", weight_hash="h", writes_enabled=True)
    ok, msg = check_in(d, expected_dest="p", expected_hash="other", stamp="2026-11-22 20:32 IST (India time)")
    assert ok is False and d.writes_enabled is False
    d2 = DeviceRecord("k", dest="p", weight_hash="h", writes_enabled=False)
    ok, _ = check_in(d2, expected_dest="p", expected_hash="h", stamp="t")
    assert ok and d2.last_check_in == "t"
    take_off_writes(d2, reason="airplane fail")
    assert d2.writes_enabled is False and "airplane fail" in d2.notes[-1]


def test_scorecard_pending_refuses_a_value():
    with pytest.raises(ValueError, match="pending"):
        Cell(dest="x", value="0.99", kind="pending")
    with pytest.raises(ValueError, match="measured"):
        Cell(dest="x", value=None, kind="measured")
    s = Scorecard("Fieldnote")
    s.add(Cell(dest="lab-55a", value="wrong-route-to-door 0/8", kind="measured",
               stamp="2026-11-22 19:44 IST (India time)"))
    s.add(Cell(dest="lab-57b", value="RESULT-PENDING", kind="pending"))
    s.add(Cell(dest="lab-58b", value="reader-run", kind="reader_run"))
    assert s.pending_count() == 1


def test_ethics_gaps():
    r = EthicsReview(dest="q4")
    assert not r.ready and "confirm_on_writes" in r.gaps()
    r.privacy_classes_named = r.remote_allowed_explicit = r.confirm_on_writes = True
    r.danger_cap_zero_for_dont_file = r.technician_sentence_in_runbook = True
    r.customer_sentence_in_runbook = r.scorecard_has_no_invented_rows = r.airplane_tested = True
    assert r.ready

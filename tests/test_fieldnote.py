import importlib.util
from pathlib import Path

from fieldnote.corpus import build_corpus
from fieldnote.scoreboard import read, record

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_is_deterministic():
    assert build_corpus(5, seed=7) == build_corpus(5, seed=7)
    assert build_corpus(1, seed=7).startswith("Work order 76510 (Leeds).")


def test_scoreboard_appends(tmp_path):
    p = tmp_path / "s.csv"
    record(1, "a", path=p, p95_latency_s=1.0)
    record(2, "b", path=p, note="x")
    rows = read(p)
    assert [r["system"] for r in rows] == ["a", "b"]


def test_cost_model_v2_flags_slow_laptop():
    spec = importlib.util.spec_from_file_location("v2", ROOT / "labs/ch01-the-case-for-small/cost_latency_v2.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    rows = {r[0]: r for r in v2.main([])}
    assert rows["2B on technician laptop"][4] == "TOO SLOW"
    rows = {r[0]: r for r in v2.main(["--requests", "3600", "--in-tokens", "900", "--out-tokens", "80"])}
    assert rows["2B on technician laptop"][4] == "ok"


def test_note_validator():
    from fieldnote.corpus import build_corpus
    from fieldnote.validate import is_valid_note
    lines = build_corpus(50).splitlines()
    assert all(is_valid_note(x) for x in lines)
    assert not is_valid_note("Work order 983 minutes. Follow-up visit booked.")

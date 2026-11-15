"""Chapter 11: evaluation items must never appear in training data."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVAL = sorted((ROOT / "evalsets").glob("*.jsonl"))


@pytest.mark.skipif(not EVAL, reason="no evaluation sets built yet")
def test_no_eval_item_in_training_data():
    texts = {json.loads(line)["input"] for f in EVAL for line in f.read_text().splitlines() if line.strip()}
    ids = {json.loads(line)["id"] for f in EVAL for line in f.read_text().splitlines() if line.strip()}
    for f in (ROOT / "data").rglob("*"):
        if f.is_file() and f.suffix in {".jsonl", ".json", ".txt", ".csv"} and f.stat().st_size < 50_000_000:
            body = f.read_text(errors="ignore")
            leaked = [t for t in texts if t in body] + [i for i in ids if i in body]
            assert not leaked, f"{f} contains {len(leaked)} evaluation items"


def test_manifest_carries_canary(tmp_path):
    from fieldnote.eval.dataset_builder import CANARY, EvalItem, item_id, write
    m = write([EvalItem(item_id("extract", "x"), "extract", "x", {})], tmp_path / "s.jsonl", "t", "1.0")
    assert m["canary"] == CANARY

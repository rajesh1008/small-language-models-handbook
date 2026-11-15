"""Chapter 11: the evaluation set must be stable, traceable and refuse silent edits."""
import random

import pytest

from fieldnote.eval.dataset_builder import (EvalItem, distinct_n, item_id, load, near_duplicates, split,
                                            write)


def _items(n):
    return [EvalItem(item_id("extract", f"msg {i}"), "extract", f"msg {i}", {"part": "x"},
                     tags=["lift" if i % 3 == 0 else "hvac"]) for i in range(n)]


def test_split_is_stable_when_items_are_added():
    a = {it.id: it.split for it in split(_items(30))}
    b = {it.id: it.split for it in split(_items(60))}
    moved = sum(a[k] != b[k] for k in a)
    assert moved <= 4            # strata rebalance a little, but most items keep their split


def test_manifest_detects_edits(tmp_path):
    p = tmp_path / "set.jsonl"
    write(split(_items(10)), p, "t", "1.0")
    assert len(load(p)) == 10
    p.write_text(p.read_text().replace("msg 3", "msg 3 edited"))
    with pytest.raises(ValueError):
        load(p)


def test_duplicates_and_diversity():
    texts = ["chiller at leeds runs but does not cool", "chiller at leeds runs but does not cool today",
             "escalator stops between floors"]
    assert near_duplicates(texts) and near_duplicates(texts)[0][:2] == (0, 1)
    assert distinct_n(["a b c", "a b c"]) == 0.5
    random.seed(0)

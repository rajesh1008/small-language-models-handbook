"""Chapter 11: what happens to the dev/test split when the set grows?

Deliberate failure: the split most people write first, shuffle the list with a seed and cut it in half.
Grow the set from 160 to 320 items and count how many of the original 160 change sides, and how many
former dev items (which prompts were tuned on) are now in test.
Recovery 1: dataset_builder.split(), which orders items inside each stratum by a hash of their id.
Recovery 2: a per-item hash threshold, which never moves an item but only approximates the ratio.
No model is involved; items are the template messages, tagged by equipment.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import EvalItem, item_id, split  # noqa: E402
from fieldnote.messages import make_messages  # noqa: E402


def items(n, seed=5):
    return [EvalItem(item_id("extract", m["text"] + f"#{i}"), "extract", m["text"], m["truth"],
                     tags=[m["truth"]["equipment"]]) for i, m in enumerate(make_messages(n, seed=seed))]


def naive_split(its, seed=0):
    order = list(its)
    random.Random(seed).shuffle(order)
    half = len(order) // 2
    return {it.id: ("test" if k < half else "dev") for k, it in enumerate(order)}


def report(name, before, after):
    moved = sum(before[k] != after[k] for k in before)
    dev_to_test = sum(before[k] == "dev" and after[k] == "test" for k in before)
    print(f"{name:<34}{moved:>6}/{len(before)}{dev_to_test:>16}")


small, big = items(160), items(320)        # the first 160 items of `big` are exactly `small`
assert [it.id for it in big[:160]] == [it.id for it in small]
print(f"{'split method':<34}{'moved':>10}{'dev -> test':>16}")
report("shuffle with seed, cut in half", naive_split(small), naive_split(big))
a = {it.id: it.split for it in split(items(160), key=lambda it: it.tags[0])}
b = {it.id: it.split for it in split(items(320), key=lambda it: it.tags[0])}
report("hash-ordered within stratum", a, {k: b[k] for k in a})


def hash_threshold(its, fraction=0.5):
    """Each item decides alone: test if the first 8 hex digits of sha256(id) fall below the fraction."""
    import hashlib
    return {it.id: ("test" if int(hashlib.sha256(it.id.encode()).hexdigest()[:8], 16) < fraction * 16 ** 8
                    else "dev") for it in its}


h_small, h_big = hash_threshold(small), hash_threshold(big)
report("hash threshold per item", h_small, {k: h_big[k] for k in h_small})
print(f"hash threshold: test share {sum(v == 'test' for v in h_big.values())}/320 (rank split: exactly 160)")
lifts = [it for it in split(items(320), key=lambda it: it.tags[0]) if "lift" in it.tags[0]]
print(f"stratified: lift items in test {sum(it.split == 'test' for it in lifts)}/{len(lifts)}")

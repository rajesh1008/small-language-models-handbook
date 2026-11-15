"""Shared corpus splits for the Chapter 14 labs (reuses the Chapter 13 cache and pipeline)."""
import json, os, sys
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "2")      # tokenizers' thread pool; the lab machine is shared
HERE = Path(__file__).parent
ROOT = HERE.parents[1]
CH13 = ROOT / "labs/ch13-data-for-pretraining/data"
sys.path.insert(0, str(ROOT))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.data.pipeline import Doc, default_pipeline, normalise  # noqa: E402


def load(name):
    return [json.loads(l) for l in (CH13 / name).read_text().splitlines() if l.strip()]


def splits():
    """Train and held-out text for three sources: web, Wikipedia HVAC/lifts, Fieldnote work orders."""
    web = [d.text for d in default_pipeline().run(Doc(r["id"], r["text"]) for r in load("fineweb_sample.jsonl"))]
    wiki = [normalise(d["text"]) for d in load("wikipedia.jsonl")]
    notes_tr = build_corpus(3000, seed=7).strip().split("\n")
    notes_te = build_corpus(400, seed=99).strip().split("\n")
    train = {"web": web[:-200], "wiki": wiki[:-24], "notes": notes_tr}
    test = {"web": web[-200:], "wiki": wiki[-24:], "notes": notes_te}
    return train, test


def train_iter(train):
    for src in train.values():
        yield from src

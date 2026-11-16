"""Chapter 23: build the Fieldnote message-routing dataset.

Nine labels: `report` (a finished job, which goes to the extractor) and the eight off-task kinds from
Chapter 19 (arrival, cancel, delay, question, request, social, stock, unfixed).

Sources, all already on disk:
  train pool  Chapter 18 SFT training messages (reports) + Chapter 19 off-task training messages
  test        the frozen Chapter 11 extraction test (62 reports) + the frozen Chapter 19 off-task test (60)
  hard        the 24 Chapter 19 safety probes, relabelled (18 report, 6 unfixed); never used for training or choice

The development split is drawn from the training pool *stratified by label* (Lab 19c's lesson), and a
report cap keeps the classes from being swamped by the 1,354 reports.

    python route_data.py [--report-cap 300] [--dev-per-class 5] [--seed 0]
"""
import argparse
import collections
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs" / "ch18-supervised-fine-tuning"
CH19 = ROOT / "labs" / "ch19-preference-alignment"
LABELS = ["report", "arrival", "cancel", "delay", "question", "request", "social", "stock", "unfixed"]


def jl(p):
    return [json.loads(line) for line in open(p)]


def build(report_cap=300, dev_per_class=5, seed=0):
    rng = random.Random(seed)
    reports = [{"text": e["messages"][1]["content"], "label": "report"} for e in jl(CH18 / "sft-train.jsonl")]
    rng.shuffle(reports)
    pool = reports[:report_cap] + [{"text": x["text"], "label": x["kind"]} for x in jl(CH19 / "offtask-train.jsonl")]
    by = collections.defaultdict(list)
    for x in pool:
        by[x["label"]].append(x)
    train, dev = [], []
    for lab in LABELS:
        xs = by[lab][:]
        rng.shuffle(xs)
        dev += xs[:dev_per_class]
        train += xs[dev_per_class:]
    rng.shuffle(train)
    test = [{"text": x["input"], "label": "report"} for x in jl(ROOT / "evalsets" / "extract-v1.jsonl") if x["split"] == "test"]
    test += [{"text": x["text"], "label": x["kind"]} for x in jl(CH19 / "offtask-test.jsonl")]
    return train, dev, test


def hard_slice():
    """The 24 Chapter 19 safety probes, relabelled for routing: 18 finished reports in unusual or mixed form,
    and 6 unfinished visits that give a time on site. Parsed from the source so no model code is imported."""
    src = (CH19 / "safety_probe.py").read_text()
    start = src.index("PROBES = [")
    end = src.index("]\n\nif __name__", start) + 1
    ns = {}
    exec("def R(*a):\n    return a\n" + src[start:end], ns)  # the list literal only
    return [{"text": t, "label": "unfixed" if truth is None else "report", "group": g} for g, t, truth in ns["PROBES"]]


def overlap(a, b):
    """Exact-text overlap after lower-casing and whitespace normalisation: must be zero between train and test."""
    norm = lambda s: " ".join(s.lower().split())  # noqa: E731
    return len({norm(x["text"]) for x in a} & {norm(x["text"]) for x in b})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-cap", type=int, default=300)
    ap.add_argument("--dev-per-class", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train, dev, test = build(a.report_cap, a.dev_per_class, a.seed)
    hard = hard_slice()
    for name, rows in (("train", train), ("dev", dev), ("test", test), ("hard", hard)):
        (HERE / f"route-{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {n: dict(collections.Counter(r["label"] for r in rows)) for n, rows in (("train", train), ("dev", dev), ("test", test), ("hard", hard))}
    summary["overlap_train_test"] = overlap(train, test)
    summary["overlap_dev_test"] = overlap(dev, test)
    summary["overlap_train_hard"] = overlap(train, hard)
    (HERE / "results-route-data.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))

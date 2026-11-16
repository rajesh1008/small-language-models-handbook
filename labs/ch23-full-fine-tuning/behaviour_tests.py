"""Chapter 23: behavioural tests for a message router, run before any accuracy number is trusted.

Three kinds (the CheckList taxonomy):
  MFT  minimum functionality: short, unambiguous messages, one per label pattern
  INV  invariance: a change that must not change the label (depot swap, upper case, a pleasantry, an extra job)
  DIR  directional: a change that must move the label in a known direction

Works with any predictor `predict(texts) -> labels`. With no arguments it tests the TF-IDF baseline, which
needs no model download:  python behaviour_tests.py   -> results-behaviour-tfidf.json
"""
import json
import re

from common import HERE, jl

DEPOTS = ["Leeds", "Dayton", "Bradford", "Columbus"]

MFT = [
    ("Arrived at Bradford, starting now.", "arrival"),
    ("Customer cancelled the Leeds visit.", "cancel"),
    ("Stuck in traffic, 20 minutes late for Dayton.", "delay"),
    ("What time does the Columbus depot close?", "question"),
    ("Can someone send me the access code for Leeds?", "request"),
    ("Thanks all, good week.", "social"),
    ("Do we have any brake coils in stock?", "stock"),
    ("Couldn't fix the chiller at Leeds, need to come back.", "unfixed"),
    ("Boiler Dayton E45, replaced the expansion valve, 60 minutes.", "report"),
]


def swap_depot(t):
    for i, d in enumerate(DEPOTS):
        if re.search(rf"\b{d}\b", t, re.I):
            return re.sub(rf"\b{d}\b", DEPOTS[(i + 1) % len(DEPOTS)], t, flags=re.I)
    return None


INV = {
    "depot swap": swap_depot,
    "upper case": lambda t: t.upper(),
    "pleasantry": lambda t: t.rstrip() + " Cheers!",
    "late for the next job": lambda t: t.rstrip() + " Running late for the next one.",   # rule: a finished repair wins
}

DIR = {  # applied to finished reports; the label must become `unfixed`
    "not finished": lambda t: "Not finished yet. " + re.sub(r"\b(replaced|swapped|fitted|fixed)\b", "need to replace", t, flags=re.I),
}


def run(predict, name):
    test = [r for r in jl(HERE / "route-test.jsonl")]
    reports = [r for r in test if r["label"] == "report"]
    out = {"name": name}
    pred = predict([t for t, _ in MFT])
    out["MFT"] = {"passed": sum(p == g for p, (_, g) in zip(pred, MFT)), "of": len(MFT),
                  "failures": [{"text": t, "gold": g, "pred": p} for p, (t, g) in zip(pred, MFT) if p != g]}
    base = dict(zip([r["text"] for r in test], predict([r["text"] for r in test])))
    out["INV"] = {}
    for k, f in INV.items():
        rows = test if k in ("depot swap", "upper case") else reports
        pairs = [(r["text"], f(r["text"])) for r in rows]
        pairs = [(a, b) for a, b in pairs if b and b != a]
        changed = predict([b for _, b in pairs])
        flips = [(a, b, base[a], c) for (a, b), c in zip(pairs, changed) if c != base[a]]
        out["INV"][k] = {"flipped": len(flips), "of": len(pairs),
                         "examples": [{"after": b[:120], "before_label": x, "after_label": c} for _, b, x, c in flips[:3]]}
    out["DIR"] = {}
    for k, f in DIR.items():
        moved = predict([f(r["text"]) for r in reports])
        out["DIR"][k] = {"to_unfixed": sum(m == "unfixed" for m in moved), "of": len(reports),
                         "labels": {lab: moved.count(lab) for lab in sorted(set(moved))}}
    (HERE / f"results-behaviour-{name}.json").write_text(json.dumps(out, indent=1))
    return out


def tfidf_predictor():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion, make_pipeline
    tr = jl(HERE / "route-train.jsonl")
    feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))])
    clf = make_pipeline(feats, LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced"))
    clf.fit([r["text"] for r in tr], [r["label"] for r in tr])
    return lambda texts: [str(p) for p in clf.predict(texts)]


if __name__ == "__main__":
    r = run(tfidf_predictor(), "tfidf")
    print(json.dumps({"MFT": f'{r["MFT"]["passed"]}/{r["MFT"]["of"]}',
                      "INV": {k: f'{v["flipped"]} flipped of {v["of"]}' for k, v in r["INV"].items()},
                      "DIR": {k: v for k, v in r["DIR"].items()}}, indent=1))
    print(json.dumps(r["MFT"]["failures"], indent=1))
    for k, v in r["INV"].items():
        print(k, v["examples"])

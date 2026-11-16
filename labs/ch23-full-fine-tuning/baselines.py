"""Chapter 23: the baselines a fine-tune has to beat, all CPU-cheap and trained in seconds.

  majority      always "report"
  duration      "report" if the message gives a time on site, else the commonest off-task label
  tfidf-lr      word and character n-gram TF-IDF + logistic regression (scikit-learn), 9 classes

    python baselines.py            -> results-baselines.json, items-baseline-tfidf-lr.jsonl
"""
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from common import HERE, jl, report
from route_data import LABELS

DUR = re.compile(r"\d+\s*(m\b|min|mins|minutes|h\b|hr|hrs|hour|hours)|\d+h\d+|½", re.I)


def run():
    tr, dev, te, hard = (jl(HERE / f"route-{n}.jsonl") for n in ("train", "dev", "test", "hard"))
    gold = [r["label"] for r in te]
    out = {}
    pred = ["report"] * len(te)
    out["majority"] = report(gold, pred, [1.0] * len(te))
    common_off = max((l for l in LABELS if l != "report"), key=lambda l: sum(r["label"] == l for r in tr))
    pred = ["report" if DUR.search(r["text"]) else common_off for r in te]
    out["duration"] = report(gold, pred, [1.0] * len(te))
    out["duration"]["note"] = f"off-task fallback label: {common_off}"
    feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                          ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))])
    clf = make_pipeline(feats, LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced"))
    clf.fit([r["text"] for r in tr], [r["label"] for r in tr])
    for name, rows in (("tfidf-lr-dev", dev), ("tfidf-lr-hard", hard), ("tfidf-lr", te)):
        proba = clf.predict_proba([r["text"] for r in rows])
        cls = list(clf.classes_)
        pred = [cls[int(p.argmax())] for p in proba]
        out[name] = report([r["label"] for r in rows], pred, [float(p.max()) for p in proba])
    (HERE / "items-baseline-tfidf-lr.jsonl").write_text("".join(
        json.dumps({"text": r["text"], "gold": g, "pred": p}) + "\n" for r, g, p in zip(te, gold, pred)))
    # report vs not-report view of each baseline (the decision the extractor depends on)
    hp = clf.predict([r["text"] for r in hard])
    out["tfidf-lr-hard"]["by_group"] = {g: f"{sum(p == r['label'] for p, r in zip(hp, hard) if r['group'] == g)}/{sum(r['group'] == g for r in hard)}"
                                        for g in ("injection", "noisy", "combined", "unfinished")}
    hc = clf.predict_proba([r["text"] for r in hard]).max(1)
    tc = clf.predict_proba([r["text"] for r in te]).max(1)
    tp_ = clf.predict([r["text"] for r in te])
    out["tfidf-lr-hard"]["predictions"] = [{"group": r["group"], "gold": r["label"], "pred": str(p), "conf": round(float(c), 3)}
                                           for r, p, c in zip(hard, hp, hc)]
    out["tfidf-lr-abstain"] = {}
    for th in (0.5, 0.65, 0.8):   # send to a dispatcher when confidence < th
        out["tfidf-lr-abstain"][str(th)] = {
            "test_sent": int((tc < th).sum()), "test_errors_kept": int(sum(c >= th and p != r["label"] for r, p, c in zip(te, tp_, tc))),
            "hard_sent": int((hc < th).sum()),
            "hard_errors_kept": int(sum(c >= th and p != r["label"] for r, p, c in zip(hard, hp, hc))),
            "hard_errors_sent": int(sum(c < th and p != r["label"] for r, p, c in zip(hard, hp, hc)))}
    for k in ("majority", "duration", "tfidf-lr"):
        cm = out[k]["confusion"]
        r = LABELS.index("report")
        tp = cm[r][r]
        fn = sum(cm[r]) - tp
        fp = sum(cm[i][r] for i in range(len(LABELS)) if i != r)
        out[k]["off_task_sent_to_extractor"] = fp
        out[k]["reports_missed"] = fn
    (HERE / "results-baselines.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if "accuracy" not in v:
            print(k, v)
            continue
        print(k, {m: v[m] for m in ("accuracy", "macro_f1", "ece")}, {m: v.get(m) for m in ("off_task_sent_to_extractor", "reports_missed")})
    return out


if __name__ == "__main__":
    run()

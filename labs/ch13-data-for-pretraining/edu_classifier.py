"""An educational-value classifier in the FineWeb-Edu style, small enough for a laptop.

Labels: 3,000 web documents scored 0-5 for educational value by Llama-3-70B-Instruct (the published
FineWeb-Edu annotation set). Model: TF-IDF features and ridge regression on the score, thresholded at 3.
Then: how do the Gopher rules relate to the score, what fraction of each source passes, and does the
classifier reward the topic or the vocabulary? Usage: python edu_classifier.py
"""
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, precision_score, recall_score
from scipy.stats import spearmanr

from common import load_jsonl, HERE
from sparrow.data.pipeline import normalise, quality_reasons

rows = load_jsonl("edu_annotations.jsonl")
rng = np.random.default_rng(13)
idx = rng.permutation(len(rows))
tr, cal, te = idx[:2000], idx[2000:2400], idx[2400:]
X = [normalise(r["text"])[:8000] for r in rows]
y = np.array([r["score"] for r in rows], dtype=float)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True)
Xtr = vec.fit_transform([X[i] for i in tr])
reg = Ridge(alpha=3.0).fit(Xtr, y[tr])
pred = reg.predict(vec.transform([X[i] for i in te]))
gold = y[te] >= 3
# Ridge pulls predictions towards the mean (2,000 documents, most scored 1), so a threshold of 3 on the raw
# prediction passes almost nothing. Pick the threshold on a calibration split instead, never on test.
pc = reg.predict(vec.transform([X[i] for i in cal]))
grid = np.arange(1.5, 3.01, 0.05)
best = max(grid, key=lambda t: f1_score(y[cal] >= 3, pc >= t, zero_division=0))
print(f"predicted scores on test: min {pred.min():.2f} median {np.median(pred):.2f} max {pred.max():.2f}")
print(f"calibrated threshold: {best:.2f}")
for th in (3.0, 2.5, round(float(best), 2)):
    yhat = pred >= th
    print(f"threshold {th}: precision {precision_score(gold, yhat, zero_division=0):.2f} recall {recall_score(gold, yhat):.2f} "
          f"F1 {f1_score(gold, yhat):.2f} | passes {yhat.mean():.1%} (true rate {gold.mean():.1%})")
print(f"Spearman rank correlation with the annotator: {spearmanr(pred, y[te]).correlation:.2f}")

passes = np.array([not quality_reasons(t) for t in X])
for s in range(5):
    m = y == s
    print(f"annotator score {s}: {m.sum():4d} docs, Gopher rules pass {passes[m].mean():.0%}")

names = np.array(vec.get_feature_names_out())
order = np.argsort(reg.coef_)
print("most positive features:", ", ".join(names[order[-15:]][::-1]))
print("most negative features:", ", ".join(names[order[:15]]))


def score(texts):
    return reg.predict(vec.transform([normalise(t)[:8000] for t in texts]))


wiki = [d["text"] for d in load_jsonl("wikipedia.jsonl")]
web = [d["text"] for d in load_jsonl("fineweb_sample.jsonl")]
from fieldnote.corpus import build_corpus  # noqa: E402
notes = build_corpus(600).split("\n")
notes = [" ".join(notes[i:i + 20]) for i in range(0, 600, 20)]
for name, t in (("Wikipedia HVAC/lifts", wiki), ("FineWeb sample", web), ("Fieldnote work orders", notes)):
    s = score(t)
    print(f"{name:<24} mean score {s.mean():.2f} | share passing calibrated threshold: {(s >= best).mean():.0%}")

probe = {"real lesson": "A heat pump moves heat rather than making it. In winter the refrigerant absorbs heat "
                        "from outdoor air in the evaporator, the compressor raises its pressure and temperature, "
                        "and the condenser releases that heat indoors. The ratio of heat delivered to electrical "
                        "energy used is the coefficient of performance.",
         "vocabulary only": "In this lesson students will learn and understand key concepts. Students explore "
                            "examples, define terms, and explain how the concepts are important for learning. "
                            "This lesson helps students understand and learn the concepts of the lesson.",
         "work order": "Work order 48213 (Leeds). The heat pump short cycles. Fault code E31. Emma Hughes "
                       "replaced the pressure switch in 45 minutes. Unit returned to service."}
for k, v in zip(probe, score(list(probe.values()))):
    print(f"probe '{k}': {v:.2f}")
json.dump({"threshold": float(best), "test_f1": float(f1_score(gold, pred >= best))}, open(HERE / "results-edu.json", "w"))

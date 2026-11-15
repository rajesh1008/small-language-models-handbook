"""Classic text metrics, written out so each one can be read in a minute (Chapter 10).

Exact match, accuracy, per-class precision/recall/F1 with macro averages, SQuAD-style token F1,
BLEU (corpus level, up to 4-grams, brevity penalty) and ROUGE-1/ROUGE-L F-measures.
"""
from __future__ import annotations

import math
import re
from collections import Counter


def normalise(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, ref: str) -> bool:
    return normalise(pred) == normalise(ref)


def accuracy(preds, refs) -> float:
    return sum(p == r for p, r in zip(preds, refs)) / len(refs)


def prf(preds, refs, labels=None):
    """Per-class precision, recall, F1 and their macro averages."""
    labels = labels or sorted(set(refs) | set(preds))
    out = {}
    for c in labels:
        tp = sum(p == c and r == c for p, r in zip(preds, refs))
        fp = sum(p == c and r != c for p, r in zip(preds, refs))
        fn = sum(p != c and r == c for p, r in zip(preds, refs))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = (prec, rec, 2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    macro = tuple(sum(v[i] for v in out.values()) / len(out) for i in range(3))
    return out, macro


def token_f1(pred: str, ref: str) -> float:
    p, r = normalise(pred).split(), normalise(ref).split()
    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def bleu(preds: list[str], refs: list[str], max_n: int = 4) -> float:
    """Corpus BLEU with one reference per prediction, whitespace tokens after normalisation."""
    match, total = [0] * max_n, [0] * max_n
    plen = rlen = 0
    for p, r in zip(preds, refs):
        pt, rt = normalise(p).split(), normalise(r).split()
        plen, rlen = plen + len(pt), rlen + len(rt)
        for n in range(1, max_n + 1):
            pc, rc = _ngrams(pt, n), _ngrams(rt, n)
            match[n - 1] += sum((pc & rc).values())
            total[n - 1] += max(sum(pc.values()), 0)
    if min(match) == 0:
        return 0.0
    logp = sum(math.log(m / t) for m, t in zip(match, total)) / max_n
    bp = 1.0 if plen > rlen else math.exp(1 - rlen / max(plen, 1))
    return bp * math.exp(logp)


def _lcs(a, b) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge(pred: str, ref: str) -> dict:
    p, r = normalise(pred).split(), normalise(ref).split()
    o1 = sum((Counter(p) & Counter(r)).values())
    lcs = _lcs(p, r)

    def f(m):
        if not m:
            return 0.0
        prec, rec = m / len(p), m / len(r)
        return 2 * prec * rec / (prec + rec)
    return {"rouge1": f(o1), "rougeL": f(lcs)}

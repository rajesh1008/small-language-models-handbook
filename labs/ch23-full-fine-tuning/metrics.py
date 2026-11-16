"""Chapter 23: classification metrics written out in full, so each line can be checked against the maths.

accuracy, per-class precision/recall/F1, macro-F1, confusion matrix, expected calibration error and a
paired bootstrap for the difference in accuracy between two systems scored on the same items.
"""
import random


def confusion(gold, pred, labels):
    idx = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1          # rows: true label, columns: predicted label
    return m


def per_class(gold, pred, labels):
    out = {}
    for lab in labels:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def macro_f1(gold, pred, labels):
    """Unweighted mean of per-class F1 over classes that occur in the gold labels."""
    pc = per_class(gold, pred, labels)
    present = [lab for lab in labels if pc[lab]["support"] > 0]
    return sum(pc[lab]["f1"] for lab in present) / len(present)


def accuracy(gold, pred):
    return sum(g == p for g, p in zip(gold, pred)) / len(gold)


def ece(confidences, correct, bins=10):
    """Expected calibration error: sum over bins of (bin share) * |accuracy in bin - mean confidence in bin|."""
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        ids = [i for i, c in enumerate(confidences) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if not ids:
            continue
        acc = sum(correct[i] for i in ids) / len(ids)
        conf = sum(confidences[i] for i in ids) / len(ids)
        total += len(ids) / n * abs(acc - conf)
    return total


def paired_bootstrap(correct_a, correct_b, n=10000, seed=0):
    """95% interval for mean(a) - mean(b) by resampling items; returns (diff, lo, hi, a_only, b_only)."""
    rng = random.Random(seed)
    k = len(correct_a)
    d = [int(a) - int(b) for a, b in zip(correct_a, correct_b)]
    stats = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    a_only = sum(x == 1 for x in d)
    b_only = sum(x == -1 for x in d)
    return sum(d) / k, stats[int(0.025 * n)], stats[int(0.975 * n) - 1], a_only, b_only


def fit_temperature(logits, gold_idx, grid=None):
    """Temperature scaling: choose T minimising the development NLL of softmax(logits / T).
    One parameter, fitted on held-out data; it changes confidence, never the argmax."""
    import math
    grid = grid or [0.25 + 0.05 * i for i in range(96)]          # 0.25 .. 5.0

    def nll(t):
        tot = 0.0
        for z, y in zip(logits, gold_idx):
            m = max(v / t for v in z)
            lse = m + math.log(sum(math.exp(v / t - m) for v in z))
            tot += lse - z[y] / t
        return tot / len(logits)
    return min(grid, key=nll)


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts: b right only for A, c right only for B."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

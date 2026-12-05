"""Bin fixture (p, correct) rows. Not a threshold source."""


def reliability_bins(rows, n_bins=5, p_key="p", correct_key="correct"):
    """Return per-bin accuracy versus confidence, plus a simple ECE.

    Fixture rows are never marked usable as a threshold source.
    """
    if n_bins < 1:
        raise ValueError("n_bins")
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "n": 0, "p_sum": 0.0, "correct": 0} for i in range(n_bins)]
    n = 0
    for r in rows:
        p = float(r[p_key])
        idx = min(n_bins - 1, max(0, int(p * n_bins))) if p < 1 else n_bins - 1
        bins[idx]["n"] += 1
        bins[idx]["p_sum"] += p
        bins[idx]["correct"] += int(bool(r[correct_key]))
        n += 1
    out_bins = []
    ece = 0.0
    for b in bins:
        if b["n"] == 0:
            out_bins.append({**b, "conf": None, "acc": None, "gap": None})
            continue
        conf = b["p_sum"] / b["n"]
        acc = b["correct"] / b["n"]
        gap = abs(acc - conf)
        ece += (b["n"] / n) * gap
        out_bins.append({**b, "conf": conf, "acc": acc, "gap": gap})
    return {
        "bins": out_bins,
        "ece": ece,
        "n": n,
        "usable_as_threshold": False,
        "kind": "fixture",
    }

from collections import defaultdict

def self_consistent(candidates, key, prefer=None):
    buckets = defaultdict(list)
    for c in candidates:
        buckets[key(c)].append(c)
    real = {k: v for k, v in buckets.items() if k is not None}
    if not real:
        return {"answer": None, "n": len(candidates), "mode": None, "size": 0}
    mode = max(real, key=lambda k: (len(real[k]), 0 if prefer is None else prefer(k)))
    return {"answer": real[mode][0], "n": len(candidates), "mode": mode, "size": len(real[mode])}

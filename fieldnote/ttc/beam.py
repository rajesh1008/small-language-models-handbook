def beam_step(prefixes, extend, score, k):
    kids = []
    for p in prefixes:
        for child in extend(p):
            kids.append((score(child), child))
    kids.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in kids[:k]]

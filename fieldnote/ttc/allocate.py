def under_cap(rows, cap, cost="ms", quality="q", danger="door_proposed"):
    legal = [r for r in rows if r[cost] <= cap and r.get(danger, 0) <= r.get("danger_cap", 0)]
    if not legal:
        return None
    return max(legal, key=lambda r: (r[quality], -r[cost]))

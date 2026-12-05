"""Cost per success and a banana-plot helper that is not a threshold source."""


def cost_per_success(rows, cost="cost", success="success"):
    n_ok = sum(1 for r in rows if r[success])
    total = sum(r[cost] for r in rows)
    if n_ok == 0:
        return None
    return total / n_ok


def banana_points(rows, p="p", correct="correct"):
    """Return plot points for a fixture banana. usable_as_threshold is always False."""
    points = [{"p": r[p], "correct": bool(r[correct])} for r in rows]
    usable = False
    # A score that is high when wrong and low when right is not a usable threshold signal.
    if rows:
        wrong = [r[p] for r in rows if not r[correct]]
        right = [r[p] for r in rows if r[correct]]
        if wrong and right and (sum(wrong) / len(wrong) > sum(right) / len(right)):
            usable = False
    return {
        "points": points,
        "usable_as_threshold": usable,
        "kind": "fixture",
    }

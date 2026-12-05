"""Try target A, maybe target B once. Never target C. Never posts."""


class ThirdDestError(ValueError):
    pass


def cascade(message, dest_a, check, dest_b=None, dest_c=None, posted=False):
    """Run target A, then at most one target B if check fails.

    ``check(candidate, message)`` returns ``(ok, reasons)``.
    The returned dict always has posted=False. A truthy ``posted`` argument is rejected.
    """
    if posted:
        raise ValueError("cascade must not post")
    if dest_c is not None:
        raise ThirdDestError("no third target: cap of one escalation")
    a = dest_a(message)
    ok_a, reasons_a = check(a, message)
    out = {
        "candidate": a,
        "from": "A",
        "escalated": False,
        "posted": False,
        "reasons": reasons_a,
        "passed": bool(ok_a),
        "dest_b_calls": 0,
    }
    if ok_a:
        return out
    if dest_b is None:
        return out
    b = dest_b(message)
    ok_b, reasons_b = check(b, message)
    out.update({
        "candidate": b if ok_b else a,
        "from": "B" if ok_b else "A",
        "escalated": True,
        "reasons": reasons_b if ok_b else reasons_a,
        "passed": bool(ok_b),
        "dest_b_calls": 1,
        "b_ok": bool(ok_b),
        "b_reasons": reasons_b,
    })
    return out

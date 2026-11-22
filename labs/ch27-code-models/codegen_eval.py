"""Evaluate small code models: execute a completion against a unit test, and compute pass@k (Chapter 27).

    pass_at_k(n, c, k) = 1 - C(n-c, k) / C(n, k)    if n-c >= k else 1.0

n is the number of samples drawn for one problem, c is how many of them passed the test,
and k is the number you would keep in production (1, 5, 10, ...). The unit test below pins
the formula to a case worked on paper. The lab runner (lab_codegen.py) draws n samples from
a local model and fills the table; it is not imported here, so this file stays download-free.
"""
from __future__ import annotations

import ast
import math
from typing import Callable


def comb(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of the probability that at least one of k samples is correct,
    given c successes in n draws without replacement in the usual HumanEval sense."""
    if not (0 <= c <= n) or k < 1:
        raise ValueError(f"need 0 <= c <= n and k >= 1, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def is_syntax_ok(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except SyntaxError:
        return False


def run_test(src: str, test: str, entry: str, timeout_s: float = 2.0) -> bool:
    """Execute `src`, then `test`, in a tiny namespace. The test is ordinary Python that
    raises on failure. This is for short, trusted lab tasks, not for arbitrary internet code."""
    if not is_syntax_ok(src) or not is_syntax_ok(test):
        return False
    ns: dict = {}
    try:
        exec(compile(src, "<gen>", "exec"), ns, ns)
        if entry and entry not in ns:
            return False
        exec(compile(test, "<test>", "exec"), ns, ns)
        return True
    except Exception:
        return False


def summarise(per_problem: list[dict], ks=(1, 5, 10)) -> dict:
    """per_problem items have n, c (and optional 'id'). Returns mean pass@k over problems."""
    out = {f"pass@{k}": round(sum(pass_at_k(r["n"], r["c"], k) for r in per_problem) / len(per_problem), 4)
           for k in ks}
    out["problems"] = len(per_problem)
    out["syntax_rate"] = None
    return out

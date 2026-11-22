"""pass@k and the tiny executor, no model download."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codegen_eval import is_syntax_ok, pass_at_k, run_test


def test_pass_at_k_worked():
    # n=5, c=2, k=1: 1 - C(3,1)/C(5,1) = 1 - 3/5 = 0.4
    assert abs(pass_at_k(5, 2, 1) - 0.4) < 1e-12
    # n=5, c=2, k=3: 1 - C(3,3)/C(5,3) = 1 - 1/10 = 0.9
    assert abs(pass_at_k(5, 2, 3) - 0.9) < 1e-12
    # if fewer than k failures remain, pass@k is 1
    assert pass_at_k(5, 3, 3) == 1.0
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0


def test_syntax_and_run():
    ok = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b)\n    return a + b\n"
    test = "assert add(2, 3) == 5\n"
    assert is_syntax_ok(ok) and not is_syntax_ok(bad)
    assert run_test(ok, test, "add") is True
    assert run_test(bad, test, "add") is False
    assert run_test("def add(a, b):\n    return a - b\n", test, "add") is False


if __name__ == "__main__":
    test_pass_at_k_worked()
    test_syntax_and_run()
    print("ok")

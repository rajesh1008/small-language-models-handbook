"""Chapter 11: how many items does a slice need? Width of the 95% Wilson interval by slice size and rate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.eval.harness import wilson  # noqa: E402

rates = [0.5, 0.7, 0.9, 0.97]
print(f"{'items':>6}" + "".join(f"{f'rate {r:.2f}':>16}" for r in rates))
for n in [10, 20, 30, 50, 100, 200, 400]:
    cells = []
    for r in rates:
        _, lo, hi = wilson(round(r * n), n)
        cells.append(f"{lo:.2f}-{hi:.2f}")
    print(f"{n:>6}" + "".join(f"{c:>16}" for c in cells))

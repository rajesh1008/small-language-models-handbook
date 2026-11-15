"""Chapter 5 lab: break training with a learning rate 30x too high, then recover."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_sparrow import main  # noqa: E402

print("=== failure: lr=0.1, no clipping, no warm-up benefit ===")
bad = main(["--steps", "120", "--tiny", "--lr", "0.1", "--no-clip", "--out", str(HERE / "runs-bad")])
print("=== recovery: lr=3e-3 with clipping ===")
good = main(["--steps", "120", "--tiny", "--lr", "3e-3", "--out", str(HERE / "runs-good")])
print(f"final val loss  bad={bad[-1]['val']:.3f}  good={good[-1]['val']:.3f}")

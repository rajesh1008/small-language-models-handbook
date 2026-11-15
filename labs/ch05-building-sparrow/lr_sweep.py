"""Chapter 5: sweep the peak learning rate on tiny Sparrow and compare with the unigram floor."""
import io
import math
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_sparrow import main  # noqa: E402

rows = []
for lr in [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]:
    with redirect_stdout(io.StringIO()):
        h = main(["--steps", "120", "--tiny", "--lr", str(lr), "--no-clip",
                  "--out", str(HERE / "runs-sweep" / f"lr{lr}")])
    worst = max(r["grad_norm"] for r in h)
    rows.append((lr, h[-1]["val"], worst))
    print(f"lr {lr:<7g} final val {h[-1]['val']:.3f}  max logged grad norm {worst:7.2f}")

# What does a model that ignores context score? Unigram entropy of the tiny corpus.
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

tok = BPETokenizer.load(HERE / "runs-sweep" / "lr0.1" / "tokenizer.json")
ids = tok.encode(build_corpus(800))
c = Counter(ids)
n = len(ids)
print(f"unigram entropy (context-blind model): {-sum(v / n * math.log(v / n) for v in c.values()):.3f} nats/token")

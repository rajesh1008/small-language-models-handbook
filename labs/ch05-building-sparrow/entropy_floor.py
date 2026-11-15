"""Chapter 5: the lowest loss any model can reach on the Fieldnote corpus.

Each note is built from independent random choices, so its information content is the
sum of the log of the number of options for each choice. Divide by tokens per note.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

choices = {
    "work order number": 90000, "depot": len(c.DEPOTS), "equipment": len(c.EQUIPMENT),
    "symptom": len(c.SYMPTOMS), "fault code": len(c.CODES), "technician": len(c.NAMES),
    "part": len(c.PARTS), "action": len(c.ACTIONS), "minutes": 221, "status": 4,
}
total = 0.0
for name, n in choices.items():
    total += math.log(n)
    print(f"{name:<18} {n:>6} options  {math.log(n):6.3f} nats")
print(f"{'per note':<18} {'':>14}{total:6.3f} nats")

tok = BPETokenizer.load(ROOT / "runs" / "sparrow-ch05" / "tokenizer.json")
n_tokens = len(tok.encode(c.build_corpus(10000)))
per_note = n_tokens / 10000
print(f"tokens per note {per_note:.2f}  ->  entropy floor {total / per_note:.3f} nats/token")

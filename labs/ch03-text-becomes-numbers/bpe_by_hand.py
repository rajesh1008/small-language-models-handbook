"""Chapter 3: watch byte-pair encoding learn its first merges on one short text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.tokenizer.bpe import BPETokenizer, pair_counts  # noqa: E402

text = "the chiller trips; the chiller resets; the chiller trips again"
ids = list(text.encode("utf-8"))
print(len(ids), "bytes; top pairs:",
      [(bytes(p).decode(), n) for p, n in pair_counts(ids).most_common(4)])
tok = BPETokenizer()
tok.train(text, vocab_size=266, verbose=True)
enc = tok.encode(text)
print(len(enc), "tokens:", [tok.vocab[i].decode() for i in enc])

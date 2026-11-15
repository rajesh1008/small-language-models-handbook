"""Chapter 3: the same words tokenize differently depending on what surrounds them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.corpus import build_corpus  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

tok = BPETokenizer()
tok.train(build_corpus(10000)[:50000], vocab_size=512)
show = lambda s: [tok.vocab[i].decode("utf-8", "replace") for i in tok.encode(s)]  # noqa: E731
for s in ["Work order", "Work order ", "Unit returned to service.\nWork order ",
          "Unit returned to service.\n"]:
    print(f"{s!r:45} -> {show(s)}")
ids = tok.encode(build_corpus(10000))
alone = tok.encode("Work order ")
print("standalone 'Work order ' token occurs", sum(1 for i in ids if [i] == alone), "times in",
      f"{len(ids):,} tokens")

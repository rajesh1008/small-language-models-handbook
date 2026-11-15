"""Chapter 3 lab: the character-vocabulary failure, and the byte-level fix."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

train = "The chiller trips on start. Replace the contactor.\n"
chars = sorted(set(train))
stoi = {c: i for i, c in enumerate(chars)}

new_note = "Café on Briggate: chiller at 3°C, déjà vu."
print("character vocab size:", len(chars))
try:
    ids = [stoi[c] for c in new_note]
except KeyError as e:
    print("FAILURE: character", repr(e.args[0]), "was never seen in training")

tok = BPETokenizer()
tok.train(train * 20, vocab_size=300)
ids = tok.encode(new_note)
print("byte-level ids:", len(ids), "tokens for", len(new_note), "characters")
print("round trip ok:", tok.decode(ids) == new_note)
print("'é' as bytes:", list("é".encode("utf-8")))

"""Lab 14: a tokenizer that cannot give your text back, and one that can.

Failure: a WordPiece tokenizer with the BERT-style uncased normaliser (NFD, strip accents, lowercase),
trained on the same text as Sparrow's BPE. Recovery: byte-level BPE with NFC only and single-digit splits.
Both at vocabulary 8,192. Then BPE versus Unigram versus WordPiece on fertility, and how each splits
the strings Fieldnote cares about. Usage: python lab_roundtrip.py
"""
import json, re
from collections import Counter

from common14 import splits, train_iter, HERE
from sparrow.tokenizer.train import fertility, train_tokenizer

train, test = splits()
held = [t for v in test.values() for t in v]
PROBES = ["R-410A", "Fault code E31.", "Work order 48213", "superheat 6 K", "Müller's café",
          "ΔT = 12 °C", "443682", "<|endoftext|>"]


def show(name, tok, f):
    print(f"{name:<34} round-trip {f['roundtrip']:.1%} | unknown tokens {f['unk_rate']:.3%} | "
          f"tokens/word {f['tokens_per_word']:.2f}")


print("=== failure: WordPiece with an uncased BERT normaliser ===")
wp = train_tokenizer(train_iter(train), 8192, kind="wordpiece", bert_normaliser=True)
f = fertility(wp, held)
show("wordpiece-uncased-8192", wp, f)
bad = [t for t in held if wp.decode(wp.encode(t).ids) != t]
print(f"{len(bad)} of {len(held)} held-out texts do not survive encode -> decode. First difference:")
s, d = bad[0], wp.decode(wp.encode(bad[0]).ids)
i = next(k for k in range(min(len(s), len(d))) if s[k] != d[k])
print(f"  original: {s[max(0, i - 30):i + 40]!r}\n  decoded:  {d[max(0, i - 30):i + 40]!r}")
for p in PROBES[:6]:
    print(f"  {p!r:<18} -> {wp.decode(wp.encode(p).ids)!r}")

print("\n=== recovery: byte-level BPE, NFC only, digits split ===")
bpe = train_tokenizer(train_iter(train), 8192)
f = fertility(bpe, held)
show("bpe-bytelevel-8192", bpe, f)
print("first-character check: unseen script ->", repr(bpe.decode(bpe.encode("Kälte 冷却 ✓").ids)))

print("\n=== three algorithms, same text, same size ===")
res = {}
for kind in ("bpe", "unigram-naive", "unigram", "wordpiece"):
    tok = bpe if kind == "bpe" else train_tokenizer(train_iter(train), 8192, kind=kind.split("-")[0],
                                                    naive_unigram=kind.endswith("naive"))
    f = {k: fertility(tok, t) for k, t in test.items()}
    res[kind] = {k: round(v["tokens_per_word"], 3) for k, v in f.items()}
    show(f"{kind}-8192 (cased)", tok, fertility(tok, held))
    for p in PROBES:
        print(f"    {p!r:<18} {tok.encode(p).tokens}")

# SentencePiece's own trainer, Unigram with byte fallback: unseen characters become byte pieces, not <unk>
import io
import sentencepiece as spm
buf = io.BytesIO()
spm.SentencePieceTrainer.train(sentence_iterator=iter([t for t in train_iter(train)]), model_writer=buf,
                               vocab_size=8192, model_type="unigram", byte_fallback=True, split_digits=True,
                               normalization_rule_name="identity", remove_extra_whitespaces=False,
                               max_sentence_length=1 << 20, num_threads=2, minloglevel=2,
                               user_defined_symbols=["<|endoftext|>"])
sp = spm.SentencePieceProcessor(model_proto=buf.getvalue())
n_tok = sum(len(sp.encode(t)) for t in held)
n_w = sum(len(t.split()) for t in held)
rt = sum(sp.decode(sp.encode(t)) == t for t in held) / len(held)
print(f"{'sentencepiece-unigram-8192 (bytes)':<34} round-trip {rt:.1%} | tokens/word {n_tok / n_w:.2f}")
bad = [t for t in held if sp.decode(sp.encode(t)) != t]
if bad:
    s, d = bad[0], sp.decode(sp.encode(bad[0]))
    i = next((k for k in range(min(len(s), len(d))) if s[k] != d[k]), min(len(s), len(d)))
    print(f"  first difference: {s[max(0, i - 20):i + 20]!r} -> {d[max(0, i - 20):i + 20]!r}")
for p in PROBES:
    print(f"    {p!r:<18} {sp.encode(p, out_type=str)}")
res["sentencepiece"] = {k: round(sum(len(sp.encode(t)) for t in v) / sum(len(t.split()) for t in v), 3)
                        for k, v in test.items()}
print(json.dumps(res))

print("\n=== digits: merged versus split ===")
merged = train_tokenizer(train_iter(train), 8192, split_digits=False)
nums = [str(n) for n in range(1000, 10000, 7)]
for name, tok in (("digits merged", merged), ("digits split", bpe)):
    shapes = Counter(tuple(len(p.lstrip("Ġ")) for p in tok.encode(" " + n).tokens) for n in nums)
    print(f"{name:<14} {len(shapes)} different splits of 1,286 four-digit numbers; commonest {shapes.most_common(3)}")
(HERE / "results-roundtrip.json").write_text(json.dumps(res, indent=1))

"""Lab 14c: a general tokenizer versus a domain-aware one, and adding tokens to a published tokenizer.

1. Train BPE-8192 on web text only, and on the Chapter 13 mixture (web + Wikipedia HVAC + work orders).
   Compare fertility on held-out work orders and HVAC articles, and how domain terms are split.
2. Add domain terms to Qwen3's tokenizer and show the cost: new embedding rows that start untrained.
Usage: python domain_vocab.py
"""
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from common14 import splits, train_iter
from sparrow.tokenizer.train import fertility, train_tokenizer

TERMS = ["compressor", "contactor", "superheat", "refrigerant", "condenser", "evaporator", "escalator",
         "thermostat", "R-410A", "chiller", "recalibrated", "hydraulic"]
train, test = splits()
general = train_tokenizer(iter(train["web"]), 8192)
mixed = train_tokenizer(train_iter(train), 8192)
print(f"{'tokenizer':<12}{'web':>7}{'wiki':>7}{'notes':>7}   tokens/word on held-out text")
for name, tok in (("web-only", general), ("mixture", mixed)):
    f = {k: fertility(tok, v)["tokens_per_word"] for k, v in test.items()}
    print(f"{name:<12}{f['web']:>7.3f}{f['wiki']:>7.3f}{f['notes']:>7.3f}")
print("\nhow each splits the domain terms (with a leading space, as in running text):")
single = {"web-only": 0, "mixture": 0}
for t in TERMS:
    a, b = general.encode(" " + t).tokens, mixed.encode(" " + t).tokens
    single["web-only"] += len(a) == 1
    single["mixture"] += len(b) == 1
    print(f"  {t:<14} web-only {len(a)} {a}  | mixture {len(b)} {b}")
print("single-token domain terms:", single)

qwen = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-0.6B", "tokenizer.json"))
before = {t: len(qwen.encode(" " + t).ids) for t in TERMS}
print("\nQwen3 pieces per term:", before)
n = qwen.get_vocab_size()
added = qwen.add_tokens([" " + t for t in TERMS if before[t] > 1])
print(f"added {added} tokens: vocabulary {n} -> {qwen.get_vocab_size()}; "
      f"new embedding rows to train at d_model 1024: {added * 1024:,} parameters (x2 if untied)")
print("now:", {t: len(qwen.encode(" " + t).ids) for t in TERMS})

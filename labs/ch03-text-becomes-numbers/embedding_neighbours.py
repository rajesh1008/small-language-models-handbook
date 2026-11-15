"""Chapter 3: what did trained embeddings learn? Nearest neighbours in Sparrow's embedding table.

Needs the Chapter 5 checkpoint (runs/sparrow-ch05). Compares trained and untrained tables.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
tok = BPETokenizer.load(run / "tokenizer.json")
trained = ck["state"]["tok_emb.weight"]
torch.manual_seed(0)
untrained = Sparrow(SparrowConfig(**ck["cfg"])).tok_emb.weight.detach()
names = {i: tok.vocab[i].decode("utf-8", "replace") for i in range(tok.vocab_size)}
lookup = {v: k for k, v in names.items()}


def neighbours(table, word, k=4):
    e = F.normalize(table, dim=-1)
    sims = e @ e[lookup[word]]
    sims[lookup[word]] = -1
    top = sims.topk(k)
    return ", ".join(f"{names[i]!r} {v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))


for word in ["3", "7", " (Leeds). The ", "E24", " minutes. Awaiting parts.\n"]:
    if word not in lookup:
        continue
    print(f"{word!r}")
    print(f"  trained:   {neighbours(trained, word)}")
    print(f"  untrained: {neighbours(untrained, word)}")

digits = [lookup[str(i)] for i in range(10) if str(i) in lookup]
e = F.normalize(trained, dim=-1)
within = (e[digits] @ e[digits].T)[~torch.eye(len(digits), dtype=torch.bool)].mean().item()
overall = (e @ e.T)[~torch.eye(len(e), dtype=torch.bool)].mean().item()
print(f"mean cosine similarity: among the {len(digits)} digit tokens {within:.2f}, among all tokens {overall:.2f}")

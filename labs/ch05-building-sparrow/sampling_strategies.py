"""Chapter 5: greedy, temperature, top-k, top-p and min-p, measured on Sparrow.

For each strategy, generate 40 notes from the frequent-token prompt and report the share that pass
the note validator and how many distinct (equipment, symptom, fault code) triples the valid ones use.
"""
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.validate import is_valid_note  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")
PROMPT = " minutes. Unit returned to service.\nWork order "
N, NEW = 40, 50
TRIPLE = re.compile(r"\. The (.+?)\. Fault code (E\d+)\.")  # equipment + symptom, code


def filter_logits(logits, temperature, top_k=None, top_p=None, min_p=None):
    if temperature == 0:                                   # greedy: keep only the best token
        keep = logits == logits.max(-1, keepdim=True).values
        return logits.masked_fill(~keep, float("-inf"))
    logits = logits / temperature
    probs = F.softmax(logits, -1)
    if top_k is not None:
        kth = torch.topk(logits, top_k).values[:, [-1]]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None:                                  # smallest set with cumulative prob >= p
        sp, idx = probs.sort(-1, descending=True)
        drop = sp.cumsum(-1) - sp > top_p
        logits = logits.masked_fill(drop.scatter(-1, idx, drop), float("-inf"))
    if min_p is not None:                                  # drop tokens below min_p x the top prob
        logits = logits.masked_fill(probs < min_p * probs.max(-1, keepdim=True).values, float("-inf"))
    return logits


@torch.no_grad()
def sample(**kw):
    torch.manual_seed(0)
    idx = torch.tensor([tok.encode(PROMPT)] * N)
    for _ in range(NEW):
        logits = model(idx[:, -model.cfg.context_length:])[0][:, -1, :]
        idx = torch.cat([idx, torch.multinomial(F.softmax(filter_logits(logits, **kw), -1), 1)], 1)
    return [tok.decode(r) for r in idx.tolist()]


STRATEGIES = [("greedy", dict(temperature=0)),
              ("T=0.8, top-k 40", dict(temperature=0.8, top_k=40)),
              ("T=1.0, no filter", dict(temperature=1.0)),
              ("T=1.0, top-p 0.9", dict(temperature=1.0, top_p=0.9)),
              ("T=1.0, min-p 0.1", dict(temperature=1.0, min_p=0.1)),
              ("T=1.5, no filter", dict(temperature=1.5)),
              ("T=1.5, top-p 0.9", dict(temperature=1.5, top_p=0.9)),
              ("T=1.5, min-p 0.1", dict(temperature=1.5, min_p=0.1))]
print(f"{'strategy':<18}{'valid':>7}{'distinct triples':>18}")
for name, kw in STRATEGIES:
    notes = [t[t.index("Work order "):].split("\n")[0] for t in sample(**kw)]
    valid = [n for n in notes if is_valid_note(n)]
    triples = {m.groups() for n in valid if (m := TRIPLE.search(n))}
    print(f"{name:<18}{len(valid):>4}/{N}{len(triples):>18}", flush=True)

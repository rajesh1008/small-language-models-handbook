"""Chapter 10: does Qwen3-0.6B know GSM8K's test questions by heart? Two cheap probes.

1. Verbatim completion: give the first half of a question, decode 20 tokens greedily, and count how
   often the continuation matches the original exactly (first 8 tokens).
2. Min-K% probability: the mean log-probability of the 20% least likely tokens of the question.
   Text seen in training tends to have fewer very surprising tokens (higher Min-K%).
Compared across 100 test questions, 100 training questions, and the same 100 test questions with every
person's name swapped for another (same numbers, same structure, text the model cannot have seen).
"""
import random
import re

import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).eval()


def load(split):
    return pd.read_parquet(hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet",
                                           repo_type="dataset"))["question"].tolist()


test, train = load("test")[:100], load("train")[1000:1100]
NAMES = ["Priya", "Tomasz", "Aisha", "Callum", "Ingrid", "Mateo", "Yuki", "Kwame", "Saoirse", "Dmitri"]
rng = random.Random(3)


def swap_names(q):
    caps = set(re.findall(r"\b[A-Z][a-z]{2,}\b", q)) - {"How", "What", "If", "The", "She", "He", "They", "Each",
                                                         "Then", "There", "After", "In", "On", "At", "A", "It"}
    for name in caps:
        if q.count(name) >= 1 and not re.search(rf"\b{name}\b\s*(day|week|month)", q):
            q = re.sub(rf"\b{name}\b", rng.choice(NAMES), q)
    return q


swapped = [swap_names(q) for q in test]


@torch.no_grad()
def probe(qs, k=0.2):
    verbatim, mink = 0, []
    for q in qs:
        ids = tok(q, return_tensors="pt")["input_ids"]
        logp = F.log_softmax(model(ids).logits[0, :-1], -1).gather(1, ids[0, 1:, None])[:, 0]
        n = max(1, int(len(logp) * k))
        mink.append(logp.sort().values[:n].mean().item())
        half = ids.shape[1] // 2
        target = ids[0, half:half + 8].tolist()
        out = model.generate(ids[:, :half], max_new_tokens=len(target), do_sample=False)
        verbatim += out[0, half:].tolist() == target
    return verbatim, sum(mink) / len(mink)


print(f"{'set':<34}{'verbatim 8-token continuations':>32}{'Min-20% log-prob':>18}")
for name, qs in [("GSM8K test (100)", test), ("GSM8K train (100)", train), ("test, names swapped (100)", swapped)]:
    v, m = probe(qs)
    print(f"{name:<34}{v:>28}/100{m:>18.3f}", flush=True)

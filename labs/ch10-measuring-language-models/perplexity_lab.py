"""Chapter 10: perplexity across three models and two texts, and why per-token numbers mislead.

Models: Sparrow (Chapter 5, 512-token BPE, trained on Fieldnote notes), GPT-2 (124M) and Qwen3-0.6B.
Texts: 200 held-out Fieldnote notes (a seed Sparrow never saw) and 60 GSM8K training questions (plain English).
"""
import sys
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus  # noqa: E402
from sparrow.eval.perplexity import score  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

torch.set_num_threads(2)
notes = "\n".join(corpus.build_corpus(200, seed=99).split("\n")[:200])
gsm = pd.read_parquet(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet", repo_type="dataset"))
prose = "\n\n".join(gsm["question"].iloc[:60])
TEXTS = {"Fieldnote notes": notes, "English questions": prose}

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
sp = Sparrow(SparrowConfig(**ck["cfg"])).eval()
sp.load_state_dict(ck["state"])
sp_tok = BPETokenizer.load(run / "tokenizer.json")


def hf(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    return tok, (lambda ids: m(ids).logits)


MODELS = {"Sparrow (6.4M?)": (sp_tok.encode, lambda ids: sp(ids)[0], 128)}
for name in ["openai-community/gpt2", "Qwen/Qwen3-0.6B"]:
    tok, fn = hf(name)
    MODELS[name.split("/")[-1]] = (lambda t, tok=tok: tok(t)["input_ids"], fn, 128)
MODELS["Sparrow (6.4M?)"] = MODELS.pop("Sparrow (6.4M?)")
sp_params = sum(p.numel() for p in sp.parameters())
MODELS = {f"Sparrow ({sp_params / 1e6:.1f}M)" if k.startswith("Sparrow") else k: v for k, v in MODELS.items()}

print(f"{'model':<18}{'text':<19}{'tokens':>7}{'bytes/tok':>10}{'ppl/token':>11}{'bits/byte':>10}")
for tname, text in TEXTS.items():
    nbytes = len(text.encode())
    for mname, (enc, fn, ctx) in MODELS.items():
        ids = enc(text)
        r = score(fn, ids, nbytes, context=ctx, stride=ctx // 2)
        print(f"{mname:<18}{tname:<19}{len(ids):>7}{nbytes / len(ids):>10.2f}{r.perplexity:>11.2f}{r.bits_per_byte:>10.3f}",
              flush=True)

print("\nwindowing (Qwen3-0.6B, English questions):")
enc, fn, _ = MODELS["Qwen3-0.6B"]
ids, nbytes = enc(prose), len(prose.encode())
for ctx, stride in [(32, None), (128, None), (128, 32), (512, None), (512, 128)]:
    r = score(fn, ids, nbytes, context=ctx, stride=stride)
    print(f"  context {ctx:>4}, {'stride ' + str(stride) if stride else 'no overlap':<11} ppl {r.perplexity:7.2f}  bits/byte {r.bits_per_byte:.3f}", flush=True)

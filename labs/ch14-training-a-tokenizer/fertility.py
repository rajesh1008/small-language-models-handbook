"""Lab 14a: fertility by vocabulary size, for Sparrow's own BPE tokenizers and three published ones.

Fertility = tokens per whitespace-separated word on held-out text. Also prints the share of a
30M-parameter Sparrow that the embedding table would take at each size. Usage: python fertility.py
"""
import json, time
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

from common14 import splits, train_iter, HERE
from sparrow.tokenizer.train import fertility, train_tokenizer

SIZES = [512, 1024, 2048, 4096, 8192, 16384, 32768]
D, CORE = 384, 21_243_264          # Sparrow-30M: d_model 384, 12 layers; non-embedding parameters
REFS = {"gpt2": "openai-community/gpt2", "smollm2": "HuggingFaceTB/SmolLM2-135M", "qwen3": "Qwen/Qwen3-0.6B"}

train, test = splits()
print("train bytes:", {k: sum(len(t.encode()) for t in v) for k, v in train.items()})
rows = []
for v in SIZES:
    t0 = time.time()
    tok = train_tokenizer(train_iter(train), v)
    f = {k: fertility(tok, t) for k, t in test.items()}
    emb = tok.get_vocab_size() * D
    row = {"name": f"sparrow-bpe-{v}", "vocab": tok.get_vocab_size(), "emb_share": emb / (emb + CORE),
           **{f"{k}_tpw": round(x["tokens_per_word"], 3) for k, x in f.items()},
           **{f"{k}_bpt": round(x["bytes_per_token"], 2) for k, x in f.items()},
           "roundtrip": min(x["roundtrip"] for x in f.values()), "train_s": round(time.time() - t0, 1)}
    rows.append(row)
    tok.save(str(HERE / f"tok-bpe-{v}.json"))
    print(json.dumps(row), flush=True)
for name, repo in REFS.items():
    tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
    f = {k: fertility(tok, t) for k, t in test.items()}
    rows.append({"name": name, "vocab": tok.get_vocab_size(),
                 **{f"{k}_tpw": round(x["tokens_per_word"], 3) for k, x in f.items()},
                 **{f"{k}_bpt": round(x["bytes_per_token"], 2) for k, x in f.items()},
                 "roundtrip": min(x["roundtrip"] for x in f.values())})
    print(json.dumps(rows[-1]), flush=True)
(HERE / "results-fertility.json").write_text(json.dumps(rows, indent=1))

print(f"\n{'tokenizer':<18}{'vocab':>8}{'web':>7}{'wiki':>7}{'notes':>7}{'emb share':>11}")
for r in rows:
    es = f"{r['emb_share']:.1%}" if "emb_share" in r else "-"
    print(f"{r['name']:<18}{r['vocab']:>8}{r['web_tpw']:>7.2f}{r['wiki_tpw']:>7.2f}{r['notes_tpw']:>7.2f}{es:>11}")

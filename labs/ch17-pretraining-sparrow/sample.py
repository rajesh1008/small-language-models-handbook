"""Chapter 17: greedy and sampled continuations from a run's latest checkpoint (or a named step).

python sample.py pilot-30m [--step 800]
Prompts are fixed so outputs from different checkpoints can be compared. Seed 0, top-k 40, temperature 0.8.
"""
import argparse, json, os, sys
from pathlib import Path
import torch

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(int(os.environ.get("LAB_THREADS", "2")))
from tokenizers import Tokenizer  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402

PROMPTS = ["The water cycle is", "Photosynthesis takes place in", "Unit 4 compressor tripped on high pressure.",
           "In 1905, Albert Einstein"]
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--step", type=int); ap.add_argument("--new", type=int, default=40)
a = ap.parse_args()
d = HERE / "runs" / a.run
path = d / (f"step-{a.step:07d}.pt" if a.step else json.loads((d / "LATEST").read_text())["path"])
st = torch.load(path, weights_only=False)
cfg = SparrowConfig(**st["config"])
m = Sparrow(cfg); m.load_state_dict(st["model"]); m.eval()
tok = Tokenizer.from_file(str(ROOT / "labs/ch14-training-a-tokenizer/tok-bpe-16384.json"))
out = {"run": a.run, "step": st["step"], "samples": []}
for p in PROMPTS:
    ids = torch.tensor([tok.encode(p).ids])
    torch.manual_seed(0)
    with torch.no_grad():
        g = m.generate(ids.clone(), a.new, temperature=1e-6, top_k=1)
        s = m.generate(ids.clone(), a.new, temperature=0.8, top_k=40)
    out["samples"].append({"prompt": p, "greedy": tok.decode(g[0, ids.shape[1]:].tolist()),
                           "sampled": tok.decode(s[0, ids.shape[1]:].tolist())})
print(json.dumps(out, indent=1, ensure_ascii=False))
with open(HERE / "results-samples.jsonl", "a") as f:
    f.write(json.dumps(out, ensure_ascii=False) + "\n")

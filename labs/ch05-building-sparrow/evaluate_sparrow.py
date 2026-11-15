"""Chapter 5: evaluate Sparrow beyond loss. Generate 100 notes and check validity, field
distributions against the corpus recipe, and memorisation (verbatim copies of training notes)."""
import collections
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
from fieldnote.validate import is_valid_note  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")
N = 100
torch.manual_seed(1)
prompt = torch.tensor([tok.encode(" minutes. Unit returned to service.\nWork order ")] * N)
with torch.no_grad():
    out = model.generate(prompt, 55, temperature=0.8, top_k=40)
notes = []
for row in out.tolist():
    t = tok.decode(row)
    notes.append(t[t.index("Work order "):].split("\n")[0])
valid = [n for n in notes if is_valid_note(n)]
print(f"valid notes: {len(valid)}/{N}")

train_notes = set(c.build_corpus(10000).split("\n"))          # the Chapter 5 training corpus
copies = sum(n in train_notes for n in valid)
bodies = {n.split("). ", 1)[1] for n in train_notes if "). " in n}   # note without number and depot
body_copies = sum(n.split("). ", 1)[1] in bodies for n in valid)
print(f"verbatim copies of a training note: {copies}/{len(valid)}")
print(f"same note body (ignoring number and depot) as some training note: {body_copies}/{len(valid)}")

depots = collections.Counter(re.search(r"\((\w+)\)", n).group(1) for n in valid)
codes = collections.Counter(re.search(r"Fault code (E\d+)", n).group(1) for n in valid)
print("depot shares:", {d: f"{k / len(valid):.0%}" for d, k in sorted(depots.items())},
      f"(recipe: {1 / len(c.DEPOTS):.0%} each)")
print("fault codes used:", len(codes), "of", len(c.CODES),
      "| most common share:", f"{codes.most_common(1)[0][1] / len(valid):.0%}",
      f"(recipe: {1 / len(c.CODES):.1%} each)")
mins = [int(re.search(r"in (\d+) minutes", n).group(1)) for n in valid]
print(f"minutes: min {min(mins)}, max {max(mins)}, distinct {len(set(mins))}")

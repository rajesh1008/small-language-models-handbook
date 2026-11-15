"""Chapter 5: turn the prompt anecdote into a measured rate of valid notes."""
import sys
from pathlib import Path

import torch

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
N = 20
for name, p in {"rare first token": "Work order ",
                "frequent first token": " minutes. Unit returned to service.\nWork order "}.items():
    torch.manual_seed(0)
    out = model.generate(torch.tensor([tok.encode(p)] * N), 50, temperature=0.8, top_k=40)
    ok = 0
    for row in out.tolist():
        text = tok.decode(row)
        first = text[text.index("Work order "):].split("\n")[0]  # the first generated note
        ok += is_valid_note(first)
    print(f"{name:<22} valid first notes: {ok}/{N}")

"""Chapter 5: where does Sparrow's remaining loss live? Loss per note slot versus the ideal.

Each note is split into regions, one per random choice: a region runs from the end of the
previous choice to the end of this one. Each token's loss is charged to the region in which
its first character falls. Ideal = log(number of options) for that choice.
"""
import math
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote import corpus as c  # noqa: E402
from sparrow.model.config import SparrowConfig  # noqa: E402
from sparrow.model.gpt import Sparrow  # noqa: E402
from sparrow.tokenizer.bpe import BPETokenizer  # noqa: E402

run = ROOT / "runs" / "sparrow-ch05"
ck = torch.load(run / "sparrow.pt")
model = Sparrow(SparrowConfig(**ck["cfg"])).eval()
model.load_state_dict(ck["state"])
tok = BPETokenizer.load(run / "tokenizer.json")

SLOTS = ["number", "depot", "equipment", "symptom", "code", "technician", "action+part", "minutes", "status"]
IDEAL = {"number": math.log(90000), "depot": math.log(4), "equipment": math.log(10),
         "symptom": math.log(10), "code": math.log(8), "technician": math.log(8),
         "action+part": math.log(6 * 15), "minutes": math.log(221), "status": math.log(4)}
PAT = re.compile(r"Work order (\d+) \((\w+)\)\. The (.+?) (" + "|".join(map(re.escape, c.SYMPTOMS))
                 + r")\. Fault code (E\d+)\. (\w+ \w+) (.+?) in (\d+) minutes\. (.+)\n")

rng = random.Random(2026)
totals, n_notes = {s: 0.0 for s in SLOTS}, 0
LEAD = " minutes. Unit returned to service.\n"   # a familiar first token (see Lab 5b)
for _ in range(60):
    notes = "".join(c.note(rng) for _ in range(2))
    full = LEAD + notes + "Work order 1"         # trailing text so the last note ends normally
    ids = tok.encode(full)
    starts, pos = [], 0
    for i in ids:                                # character offset where each token starts
        starts.append(pos)
        pos += len(tok.vocab[i].decode("utf-8", "replace"))
    with torch.no_grad():
        logits = model(torch.tensor([ids[:-1]]))[0][0]
    losses = F.cross_entropy(logits, torch.tensor(ids[1:]), reduction="none").tolist()
    for m in PAT.finditer(full, len(LEAD) - 1):
        bounds = [m.start(1) - len("Work order ")] + [m.end(g) for g in range(1, 10)]
        bounds[-1] = m.end()
        for t_start, loss in zip(starts[1:], losses):
            for k, slot in enumerate(SLOTS):
                if bounds[k] <= t_start < bounds[k + 1]:
                    totals[slot] += loss
        n_notes += 1
print(f"{'slot':<12} {'Sparrow nats':>12} {'ideal nats':>10} {'excess':>8}")
for s in SLOTS:
    v = totals[s] / n_notes
    print(f"{s:<12} {v:12.3f} {IDEAL[s]:10.3f} {v - IDEAL[s]:8.3f}")
tot = sum(totals.values()) / n_notes
print(f"{'per note':<12} {tot:12.3f} {sum(IDEAL.values()):10.3f} {tot - sum(IDEAL.values()):8.3f}  ({n_notes} notes)")

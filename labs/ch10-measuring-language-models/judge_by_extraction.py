"""Chapter 10: replace the judge's opinion with two extractions and a comparison in code.

Same 60 summaries as judge_lab.py (30 correct, 30 with one fact wrong). Extract part and minutes from the
technician's message and from the summary with Chapter 8's extraction prompt (qwen3-0.6b-local, schema on),
and call the summary consistent only if both fields match.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from extract_prompt import SYSTEM  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
sys.modules.pop("common", None)
from common import corrupt, make_messages, ollama, reference  # noqa: E402

from fieldnote.eval.harness import cohen_kappa  # noqa: E402
from fieldnote.messages import parse_record  # noqa: E402

JOBS = make_messages(30, seed=42)
rng = random.Random(9)                                    # same corruptions as judge_lab.py
PAIRS = [(j["text"], reference(j["truth"]), *corrupt(j["truth"], rng)) for j in JOBS]


def fields(text):
    r = parse_record(ollama("qwen3-0.6b-local", [{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": text}], fmt=SCHEMA, num_predict=120)) or {}
    return str(r.get("part", "")).lower().strip(), str(r.get("minutes", "")).strip()


truth, pred = [], []
for msg, good, bad, _ in PAIRS:
    m = fields(msg)
    for summary, label in ((good, "yes"), (bad, "no")):
        truth.append(label)
        pred.append("yes" if fields(summary) == m else "no")
acc = sum(t == p for t, p in zip(truth, pred)) / len(truth)
fp = sum(t == "no" and p == "yes" for t, p in zip(truth, pred))
fn = sum(t == "yes" and p == "no" for t, p in zip(truth, pred))
print(f"extract-and-compare: accuracy {acc:.0%} on 60 summaries; wrong summaries passed {fp}/30; "
      f"correct summaries failed {fn}/30; Cohen's kappa vs truth {cohen_kappa(truth, pred):.2f}")
print("(a correct summary fails when the message's own extraction is wrong: the check is only as good as its extractor)")

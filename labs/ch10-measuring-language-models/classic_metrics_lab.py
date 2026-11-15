"""Chapter 10: what BLEU and ROUGE say about customer summaries, and what they miss.

30 jobs. Reference summaries are built from each job's true record. The model (qwen3-0.6b-local) writes
its own summary from the technician's message. We score with ROUGE-L and BLEU against the reference and
with a fact check (part, minutes and depot all stated correctly). Then we score 30 corrupted references,
each with one fact wrong, the same way.
"""
import random

from common import corrupt, make_messages, ollama, reference

from fieldnote.eval.metrics import bleu, rouge

JOBS = make_messages(30, seed=41)
SYSTEM = ("Write a one-sentence summary of the technician's message for the customer. State the equipment, "
          "the depot, the part replaced and the time taken in minutes.")


def facts_ok(summary, t):
    s = summary.lower()
    return t["part"].lower() in s and str(t["minutes"]) in s and t["depot"].lower() in s


rng = random.Random(5)
rows = []
for j in JOBS:
    t = j["truth"]
    model_sum = ollama("qwen3-0.6b-local", [{"role": "system", "content": SYSTEM}, {"role": "user", "content": j["text"]}])
    bad, changed = corrupt(t, rng)
    rows.append((t, model_sum.strip(), bad, changed))
    print(f"[{len(rows):>2}] {model_sum.strip()[:110]}", flush=True)

refs = [reference(t) for t, *_ in rows]
model = [m for _, m, _, _ in rows]
bad = [b for _, _, b, _ in rows]
mr = [rouge(m, r)["rougeL"] for m, r in zip(model, refs)]
br = [rouge(b, r)["rougeL"] for b, r in zip(bad, refs)]
mf = [facts_ok(m, t) for (t, *_), m in zip(rows, model)]
bf = [facts_ok(b, t) for (t, *_), b in zip(rows, bad)]
print(f"\n{'summaries':<26}{'ROUGE-L':>8}{'BLEU':>7}{'facts right':>13}")
print(f"{'model-written':<26}{sum(mr) / 30:>8.3f}{bleu(model, refs):>7.3f}{sum(mf):>10}/30")
print(f"{'reference, one fact wrong':<26}{sum(br) / 30:>8.3f}{bleu(bad, refs):>7.3f}{sum(bf):>10}/30")
ok_r = [r for r, f in zip(mr, mf) if f]
bad_r = [r for r, f in zip(mr, mf) if not f]
print(f"\nmodel summaries with all facts right: {len(ok_r)}, mean ROUGE-L {sum(ok_r) / max(len(ok_r), 1):.3f}")
print(f"model summaries with a fact wrong or missing: {len(bad_r)}, mean ROUGE-L {sum(bad_r) / max(len(bad_r), 1):.3f}")
wins = sum(b > m for b, m, f in zip(br, mr, mf) if f)
print(f"pairs where a wrong-fact reference outscores a fully correct model summary on ROUGE-L: {wins}/{len(ok_r)}")

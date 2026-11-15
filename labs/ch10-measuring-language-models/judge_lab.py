"""Chapter 10: small models as judges. Position bias, and a reference-guided rubric that fixes most of it.

For 30 jobs, A is the correct summary and B has one fact wrong (or the reverse). The judge sees the
technician's message and both summaries and must say which is accurate. Each pair is judged in both orders.
Then the same judges score each summary on its own against the message with a yes/no rubric.
"""
import random
import sys

from common import corrupt, make_messages, ollama, reference

from fieldnote.eval.harness import cohen_kappa

JUDGES = sys.argv[1:] or ["qwen3-0.6b-local", "qwen3-1.7b"]
JOBS = make_messages(30, seed=42)
rng = random.Random(9)
PAIRS = [(j["text"], reference(j["truth"]), *corrupt(j["truth"], rng)) for j in JOBS]
AB = {"type": "object", "properties": {"verdict": {"enum": ["A", "B"]}}, "required": ["verdict"]}
YN = {"type": "object", "properties": {"consistent": {"enum": ["yes", "no"]}}, "required": ["consistent"]}
PAIR_SYS = ("You check customer summaries against a technician's message. Exactly one summary is accurate. "
            'Reply as JSON: {"verdict": "A"} or {"verdict": "B"}.')
POINT_SYS = ("You check a customer summary against the technician's message. Compare the part replaced and the "
             "time in minutes. If both match the message, the summary is consistent. "
             'Reply as JSON: {"consistent": "yes"} or {"consistent": "no"}.')


def pick(judge, msg, first, second):
    out = ollama(judge, [{"role": "system", "content": PAIR_SYS},
                         {"role": "user", "content": f"Message: {msg}\n\nSummary A: {first}\n\nSummary B: {second}"}],
                 fmt=AB, num_predict=20)
    return "A" if '"A"' in out else "B"


def point(judge, msg, summary):
    out = ollama(judge, [{"role": "system", "content": POINT_SYS},
                         {"role": "user", "content": f"Message: {msg}\n\nSummary: {summary}"}], fmt=YN, num_predict=20)
    return "yes" if '"yes"' in out else "no"


if __name__ == "__main__":
    for judge in JUDGES:
        right_ab = right_ba = consistent = consistent_right = said_a = 0
        for msg, good, bad, _ in PAIRS:
            v1 = pick(judge, msg, good, bad)          # correct answer: A
            v2 = pick(judge, msg, bad, good)          # correct answer: B
            right_ab += v1 == "A"
            right_ba += v2 == "B"
            said_a += (v1 == "A") + (v2 == "A")
            same = (v1 == "A") == (v2 == "B")         # picked the same summary both times
            consistent += same
            consistent_right += same and v1 == "A"
        truth, pred = [], []
        for msg, good, bad, _ in PAIRS:
            truth += ["yes", "no"]
            pred += [point(judge, msg, good), point(judge, msg, bad)]
        acc = sum(t == p for t, p in zip(truth, pred)) / len(truth)
        print(f"\n== judge {judge}")
        print(f"pairwise: right when correct is A {right_ab}/30, when correct is B {right_ba}/30; "
              f"chose 'A' {said_a}/60; same pick in both orders {consistent}/30 (of which right {consistent_right})")
        print(f"pointwise rubric: accuracy {acc:.0%} on 60 summaries; said yes {pred.count('yes')}/60 "
              f"(truth 30); Cohen's kappa vs truth {cohen_kappa(truth, pred):.2f}", flush=True)

"""Chapter 10 lab: a benchmark that leaked into the prompt, and how to find the leak.

Fieldnote picks its few-shot examples dynamically: for each message, the two most similar messages in an
example bank (by word overlap) go into the prompt with their records. Someone "improved" the bank by
adding every labelled message the team had, including the 40 test messages. Score the extraction task
with the clean bank and the leaked bank, then find the leak with n-gram overlap and score again.
"""
import json
import re
import sys
from pathlib import Path

from common import make_messages, ollama

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from extract_prompt import SYSTEM  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

from fieldnote.messages import parse_record, score  # noqa: E402

TEST = make_messages(40, seed=11)
CLEAN = make_messages(200, seed=99)
LEAKED = CLEAN + TEST                                       # the "improved" bank


def words(s):
    return re.findall(r"\w+", s.lower())


def similar(text, bank, k=2):
    w = set(words(text))
    return sorted(bank, key=lambda m: -len(w & set(words(m["text"]))) / len(w | set(words(m["text"]))))[:k]


def extract(text, bank):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in similar(text, bank):
        msgs += [{"role": "user", "content": ex["text"]}, {"role": "assistant", "content": json.dumps(ex["truth"])}]
    msgs.append({"role": "user", "content": text})
    return ollama("qwen3-0.6b-local", msgs, fmt=SCHEMA, num_predict=120)


def evaluate(bank, label):
    complete = fields = 0
    for m in TEST:
        s = score(parse_record(extract(m["text"], bank)), m["truth"])
        complete += all(s.values())
        fields += sum(s.values())
    print(f"{label:<44}{complete:>4}/40{fields / 200:>8.0%}", flush=True)


def ngrams(text, n):
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def contaminated(bank, test, n):
    """Bank items sharing at least one word n-gram with any test item (the classic decontamination scan)."""
    test_grams = set().union(*(ngrams(t["text"], n) for t in test))
    return [b for b in bank if ngrams(b["text"], n) & test_grams]


if __name__ == "__main__":
    print(f"{'example bank':<44}{'complete':>8}{'fields':>8}")
    evaluate(CLEAN, "clean bank (200 messages)")
    evaluate(LEAKED, "leaked bank (200 + the 40 test messages)")
    print("\ndecontamination scan of the leaked bank against the test set:")
    for n in (5, 8, 13):
        hits = contaminated(LEAKED, TEST, n)
        exact = sum(h in TEST for h in hits)
        print(f"  {n:>2}-gram overlap: {len(hits):>3} bank items flagged ({exact} are test items, {len(hits) - exact} are not)")
    test_texts = {t["text"] for t in TEST}
    exact_dupes = [b for b in LEAKED if b["text"] in test_texts]
    print(f"  exact-text match: {len(exact_dupes)} flagged")
    evaluate([b for b in LEAKED if b["text"] not in test_texts], "leaked bank after removing exact matches")

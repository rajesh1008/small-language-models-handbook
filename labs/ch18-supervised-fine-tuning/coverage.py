"""Chapter 18: line up a fine-tuned model's failures against what its training set contains.

No model is loaded; this reads only the JSONL files written by make_sft_data.py and lab_sft.py.

    python coverage.py               # split model (Lab 18d)
    python coverage.py --run masked  # masked model (Lab 18)
"""
import argparse
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
ABBREV = re.compile(r"\brtu\b|\bsplit sys\b|\ba/?c\b|\bahu\b", re.I)


def jl(p):
    return [json.loads(line) for line in open(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="split")
    a = ap.parse_args()

    gen = jl(HERE / "generated.jsonl")
    train = jl(HERE / "sft-train.jsonl")
    kept_text = {e["messages"][1]["content"] for e in train}
    kept_text |= {e["messages"][1]["content"] for e in jl(HERE / "sft-val.jsonl")}
    label = lambda e: json.loads(e["messages"][-1]["content"])

    g_eq = collections.Counter(x["record"]["equipment"] for x in gen)
    k_eq = collections.Counter(label(e)["equipment"] for e in train)
    print("equipment        generated  kept  share")
    for eq, n in g_eq.most_common():
        print(f"{eq:16s} {n:9d} {k_eq[eq]:5d}  {k_eq[eq] / n:.2f}")

    print("\nabbreviations among rejected messages")
    for eq, pat in (("rooftop unit", r"\brtu\b"), ("split system", r"split sys\b")):
        rej = [x for x in gen if x["record"]["equipment"] == eq and x["text"] not in kept_text]
        hits = sum(bool(re.search(pat, x["text"], re.I)) for x in rej)
        print(f"  {eq}: {hits} of {len(rej)} rejected used the abbreviation")
    lit = sum(label(e)["equipment"] in e["messages"][1]["content"].lower() for e in train)
    print(f"  training messages naming the equipment literally: {lit} of {len(train)}")

    by_text = {x["text"]: x for x in gen}
    dur = collections.Counter(by_text[e["messages"][1]["content"]]["dur_style"] for e in train)
    print("\nduration styles in training:", dict(dur))

    test = {x["id"]: x for x in jl(ROOT / "evalsets" / "extract-v1.jsonl") if x["split"] == "test"}
    print("test messages with an abbreviated equipment name:",
          sum(bool(ABBREV.search(x["input"])) for x in test.values()), "of", len(test))

    items = jl(HERE / f"items-{a.run}.jsonl")
    fails = [r for r in items if r["score"] < 1]
    print(f"\n{a.run}: {len(fails)} failures of {len(items)}")
    by_eq = collections.Counter(test[r["id"]]["truth"]["equipment"] for r in fails)
    n_eq = collections.Counter(x["truth"]["equipment"] for x in test.values())
    for eq, n in by_eq.most_common():
        print(f"  {eq:16s} {n} of {n_eq[eq]} test items wrong; {k_eq[eq]} training examples")
    by_field = collections.Counter(k for r in fails for k, ok in r["details"].items() if not ok)
    print("  wrong fields:", dict(by_field))
    tags = collections.Counter(t for r in fails for t in test[r["id"]]["tags"] if t.startswith("dur"))
    print("  failures by duration style:", dict(tags))


if __name__ == "__main__":
    main()

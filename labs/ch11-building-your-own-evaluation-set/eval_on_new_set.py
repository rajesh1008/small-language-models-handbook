"""Chapter 11: does the new evaluation set change the conclusion? Chapter 8's best extraction prompt on
100 template messages versus the test split of extract-v1, with intervals and slices."""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from few_shot import RULE, SYSTEM, picked  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.eval.harness import Item, bootstrap_ci, run
from fieldnote.eval.harness import load as load_results  # noqa: E402
from fieldnote.messages import FIELDS, make_messages, parse_record, score  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b-local"
HERE = Path(__file__).parent
msgs0 = [{"role": "system", "content": SYSTEM + RULE}]
for s in picked:
    msgs0 += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]


def system(it):
    return chat(MODEL, msgs0 + [{"role": "user", "content": it.input}], fmt=SCHEMA, timeout=600,
                options={"temperature": 0, "seed": 1, "repeat_penalty": 1.0, "num_thread": 2, "num_ctx": 2048}).text


def scorer(out, it):
    s = score(parse_record(out), it.truth)
    return float(all(s.values())), s


templ = [Item(f"t{i}", m["text"], m["truth"], ["template"]) for i, m in enumerate(make_messages(100, seed=11))]
new = [Item(e.id, e.input, e.truth, e.tags) for e in load(ROOT / "evalsets" / "extract-v1.jsonl", "test")]
tag = MODEL.replace(":", "_")
CH10 = ROOT / "labs" / "ch10-measuring-language-models" / "items-3_examples_plus_rule.jsonl"
for name, items in [("template messages (100)", templ), (f"extract-v1 test split ({len(new)})", new)]:
    if name.startswith("template") and MODEL == "qwen3-0.6b-local" and CH10.exists():
        # Same model, prompt, settings and 100 messages as Chapter 10's bootstrap lab: reuse its per-item results.
        res = load_results(CH10)
        print(f"(template results reused from {CH10.name})")
    else:
        res = run(system, scorer, items, out=HERE / f"items-{tag}-{name.split()[0]}.jsonl")
    m, lo, hi = bootstrap_ci([r.score for r in res])
    fields = {f: sum(r.details[f] for r in res) / len(res) for f in FIELDS}
    print(f"{MODEL} on {name}: complete {m:.2f} [{lo:.2f}, {hi:.2f}]; "
          + ", ".join(f"{f} {v:.0%}" for f, v in fields.items()), flush=True)
    if name.startswith("extract"):
        by = defaultdict(list)
        for it, r in zip(items, res):
            for t in it.tags:
                by[t].append(r.score)
        print("  slices: " + "; ".join(f"{t} {sum(v) / len(v):.2f} (n={len(v)})" for t, v in sorted(by.items())))

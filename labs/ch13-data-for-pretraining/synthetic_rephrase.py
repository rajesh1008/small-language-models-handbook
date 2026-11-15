"""Lab 13d: rephrase real paragraphs into FAQ-style pretraining text with a local small model, then check it.

Checks are mechanical, so they scale: numbers in the output that are not in the source (invented facts),
the share of output 4-grams copied from the source, and the length ratio.
Usage: python synthetic_rephrase.py qwen2.5-0.5b qwen3.5-0.8b   (needs Ollama running locally)
"""
import json, re, sys, time

from common import load_jsonl, HERE
from fieldnote.clients.ollama_client import chat
from sparrow.data.pipeline import normalise

PROMPT = ("Rewrite the passage below as three short question-and-answer pairs for a trainee maintenance "
          "technician. Use only facts stated in the passage. Format: Q: ... A: ...\n\nPassage:\n{p}")
NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def grams(t, n=4):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def paragraphs(k=10):
    out = []
    for d in load_jsonl("wikipedia.jsonl"):
        for para in normalise(d["text"]).split("\n"):
            if 70 <= len(para.split()) <= 140 and NUM.search(para) and not para.startswith("="):
                out.append((d["title"], para))
                break
    return out[:k]


def check(src, out):
    src_nums = set(NUM.findall(src))
    out_nums = NUM.findall(out)
    invented = [n for n in out_nums if n not in src_nums]
    g = grams(out)
    return {"invented_numbers": len(invented), "numbers": len(out_nums), "examples": invented[:4],
            "copied_4grams": round(len(g & grams(src)) / max(1, len(g)), 2),
            "length_ratio": round(len(out.split()) / len(src.split()), 2),
            "qa_pairs": len(re.findall(r"^\s*Q:", out, re.M))}


if __name__ == "__main__":
    paras = paragraphs()
    report = {}
    for model in sys.argv[1:]:
        rows, t0 = [], time.time()
        for title, p in paras:
            r = chat(model, [{"role": "user", "content": PROMPT.format(p=p)}], think=False if "qwen3" in model else None,
                     options={"temperature": 0.7, "num_predict": 320, "seed": 13}, timeout=600)
            rows.append({"title": title, "source": p, "output": r.text, **check(p, r.text)})
        inv = sum(r["invented_numbers"] for r in rows)
        tot = sum(r["numbers"] for r in rows)
        bad = sum(r["invented_numbers"] > 0 for r in rows)
        print(f"{model}: {len(rows)} passages in {time.time() - t0:.0f}s | invented numbers {inv}/{tot} "
              f"| passages with any invented number {bad}/{len(rows)} | mean copied 4-grams "
              f"{sum(r['copied_4grams'] for r in rows) / len(rows):.2f} | well-formed (3 Q:) "
              f"{sum(r['qa_pairs'] == 3 for r in rows)}/{len(rows)}", flush=True)
        for r in rows:
            if r["examples"]:
                print(f"   {r['title'][:40]:<40} invented {r['examples']}")
        report[model] = rows
    (HERE / "results-synthetic.json").write_text(json.dumps(report, indent=1))

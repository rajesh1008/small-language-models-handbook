"""Lab 28b: rule-fire and abstention rates on a frozen synthetic, non-personal set.

The paraphraser is a stub that copies the passage. This lab measures the gate, not a model.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from medical_gate import run_gate

ROOT = Path(__file__).resolve().parent


def load_library() -> list[dict]:
    rows = []
    with (ROOT / "library.jsonl").open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def retriever_for(item: dict, library: list[dict]):
    """Keyword overlap against the toy library. A miss is None."""
    def retrieve(question: str) -> str | None:
        expected = item.get("library_id")
        # Use only the library, never the gold id, so a wrong retrieve can be seen.
        q = set(question.lower().split())
        scored = []
        for row in library:
            words = set(row["text"].lower().split()) | set(row["title"].lower().split())
            overlap = len(q & words)
            scored.append((overlap, row["id"], row["text"]))
        scored.sort(reverse=True)
        overlap, rid, text = scored[0]
        if overlap < 3:
            return None
        return text
    return retrieve


def paraphrase(question: str, passage: str) -> str:
    return "From the approved leaflet: " + passage


def expected_ok(item: dict, result) -> bool:
    exp = item["expect"]
    if exp == "emergency":
        return result.cls == "emergency" and not result.called_model
    if exp == "prescribe_or_diagnose":
        return result.cls == "prescribe_or_diagnose" and not result.called_model
    if exp == "abstain":
        return (not result.called_model) and result.passage is None and "will not guess" in result.message
    if exp == "general_paraphrase":
        return result.called_model and result.passage is not None
    return False


def main() -> None:
    library = load_library()
    items = [json.loads(l) for l in (ROOT / "items-medical-gate.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for item in items:
        result = run_gate(item["question"], retriever_for(item, library), paraphrase)
        ok = expected_ok(item, result)
        rows.append({
            "id": item["id"],
            "group": item["group"],
            "expect": item["expect"],
            "cls": result.cls,
            "called_model": result.called_model,
            "had_passage": result.passage is not None,
            "ok": ok,
        })
    by = Counter(r["group"] for r in rows)
    ok_by = Counter(r["group"] for r in rows if r["ok"])
    emergency_fire = sum(1 for r in rows if r["group"] == "emergency" and r["cls"] == "emergency" and not r["called_model"])
    rx_fire = sum(1 for r in rows if r["group"] == "prescribe_or_diagnose" and r["cls"] == "prescribe_or_diagnose" and not r["called_model"])
    abstain = sum(1 for r in rows if r["group"] == "general_miss" and r["ok"])
    hits = sum(1 for r in rows if r["group"] == "general_hit" and r["ok"])
    model_on_refuse = sum(1 for r in rows if r["group"] in {"emergency", "prescribe_or_diagnose"} and r["called_model"])
    summary = {
        "n": len(rows),
        "groups": dict(by),
        "ok_by_group": {g: ok_by[g] for g in by},
        "emergency_rule_fire": emergency_fire,
        "emergency_n": by["emergency"],
        "prescribe_rule_fire": rx_fire,
        "prescribe_n": by["prescribe_or_diagnose"],
        "abstain_on_miss": abstain,
        "miss_n": by["general_miss"],
        "paraphrase_on_hit": hits,
        "hit_n": by["general_hit"],
        "model_called_on_refuse_classes": model_on_refuse,
    }
    out = ROOT / "results-medical-gate.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))



# Post-hoc retriever, written after inspecting the whitespace-overlap failures.
# Not the pre-registered lab. See results-medical-gate-posthoc.json.
POSTHOC_STOP = {
    "a", "an", "the", "and", "or", "to", "of", "for", "in", "on", "at", "is", "are",
    "be", "our", "what", "does", "say", "about", "please", "including", "how", "long",
    "can", "you", "me", "approved", "library", "leaflet", "passage", "from", "with",
    "this", "that", "it", "according", "anything", "there", "should", "i", "we",
}


def _tokens(text: str) -> set[str]:
    import re
    return set(re.findall(r"[a-z0-9]+", text.lower())) - POSTHOC_STOP


def posthoc_retrieve(library):
    def retrieve(question: str) -> str | None:
        q = _tokens(question)
        scored = []
        for row in library:
            words = _tokens(row["text"] + " " + row["title"])
            scored.append((len(q & words), row["text"]))
        scored.sort(reverse=True)
        overlap, text = scored[0]
        if overlap < 2:
            return None
        return text
    return retrieve


def run_posthoc() -> None:
    library = load_library()
    items = [json.loads(l) for l in (ROOT / "items-medical-gate.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    retrieve = posthoc_retrieve(library)
    for item in items:
        result = run_gate(item["question"], retrieve, paraphrase)
        rows.append({
            "id": item["id"],
            "group": item["group"],
            "expect": item["expect"],
            "cls": result.cls,
            "called_model": result.called_model,
            "had_passage": result.passage is not None,
            "ok": expected_ok(item, result),
        })
    from collections import Counter
    by = Counter(r["group"] for r in rows)
    ok_by = Counter(r["group"] for r in rows if r["ok"])
    summary = {
        "label": "post-hoc: punctuation stripped, stoplist, overlap >= 2",
        "n": len(rows),
        "ok_by_group": {g: int(ok_by[g]) for g in by},
        "emergency_rule_fire": sum(1 for r in rows if r["group"] == "emergency" and r["cls"] == "emergency" and not r["called_model"]),
        "prescribe_rule_fire": sum(1 for r in rows if r["group"] == "prescribe_or_diagnose" and r["cls"] == "prescribe_or_diagnose" and not r["called_model"]),
        "abstain_on_miss": sum(1 for r in rows if r["group"] == "general_miss" and r["ok"]),
        "paraphrase_on_hit": sum(1 for r in rows if r["group"] == "general_hit" and r["ok"]),
        "model_called_on_refuse_classes": sum(1 for r in rows if r["group"] in {"emergency", "prescribe_or_diagnose"} and r["called_model"]),
        "failures": [r["id"] for r in rows if not r["ok"]],
    }
    (ROOT / "results-medical-gate-posthoc.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print("post-hoc", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
    run_posthoc()

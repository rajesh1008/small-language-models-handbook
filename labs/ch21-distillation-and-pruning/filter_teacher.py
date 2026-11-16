"""Chapter 21: a cheap verifier on the teacher's records, needing no ground truth.

A teacher record passes if (1) no field is null (every training message is a finished job report), and
(2) every string value appears in the message text, ignoring case. Records that fail are dropped, or, with
--fallback, replaced by the generator's record (only possible here because the generator's records exist).
Reports how well the check finds the records that disagree with the generator's: precision and recall.

    python3 filter_teacher.py [--fallback] --out sft-train-teacher-filtered.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CH18 = HERE.parent / "ch18-supervised-fine-tuning"
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.messages import score  # noqa: E402  (the same field comparison the tests use)


def passes(rec: dict, text: str) -> tuple[bool, str]:
    low = text.lower()
    for k, v in rec.items():
        if v is None:
            return False, f"null {k}"
        if isinstance(v, str) and v.lower() not in low:
            return False, f"{k} not in message"
    return True, ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fallback", action="store_true")
    ap.add_argument("--out", default=str(HERE / "sft-train-teacher-filtered.jsonl"))
    a = ap.parse_args(argv)
    gen = {json.loads(l)["messages"][1]["content"]: json.loads(l) for l in (CH18 / "sft-train.jsonl").read_text().splitlines()}
    out, reasons, tp = [], {}, 0
    n = disagree = flagged = 0
    for l in (HERE / "sft-train-teacher.jsonl").read_text().splitlines():
        e = json.loads(l)
        text, rec = e["messages"][1]["content"], json.loads(e["messages"][2]["content"])
        g = json.loads(gen[text]["messages"][2]["content"])
        wrong = not all(score(rec, g).values())
        ok, why = passes(rec, text)
        n += 1; disagree += wrong
        if not ok:
            flagged += 1; tp += wrong; reasons[why] = reasons.get(why, 0) + 1
            if a.fallback:
                out.append(gen[text])
        else:
            out.append(e)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    res = {"records": n, "disagree_with_generator": disagree, "flagged": flagged, "flagged_and_disagree": tp,
           "precision": round(tp / max(flagged, 1), 3), "recall": round(tp / max(disagree, 1), 3),
           "missed_disagreements": disagree - tp, "kept": len(out), "fallback": a.fallback,
           "reasons": dict(sorted(reasons.items(), key=lambda x: -x[1]))}
    (HERE / "results-filter-teacher.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

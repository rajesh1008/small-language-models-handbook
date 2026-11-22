"""Lab 36b: vocabulary coverage and exact trim bytes, no invented complete-record.

Builds a kept-id set from the Chapter 18 train tickets plus specials, reports
how many extract-v1 test tokens would fall outside 8192 or 16384 most-frequent
ids, and the exact embedding-byte savings from vocab_trim_bytes. Does not train
a new tokenizer or claim a trimmed extract-v1 rate. Writes results-36b.json.
"""
from __future__ import annotations

import json, sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CH18 = ROOT / "labs/ch18-supervised-fine-tuning"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.append(str(CH18))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from prune import vocab_trim_bytes  # noqa: E402
from sparrow.posttrain.sft import load_jsonl  # noqa: E402

MODEL = CH18 / "runs/masked-model"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    specials = set(tok.all_special_ids or [])
    counts = Counter()
    for ex in load_jsonl(CH18 / "sft-train.jsonl"):
        for m in ex["messages"]:
            counts.update(tok.encode(m["content"], add_special_tokens=False))
    # most frequent, always keeping specials
    def kept(n):
        pool = [i for i, _ in counts.most_common() if i not in specials]
        return set(list(specials) + pool[: max(0, n - len(specials))])

    test = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
    test_ids = []
    for it in test:
        test_ids.extend(tok.encode(it.input, add_special_tokens=False))
    rows = {}
    for n in (8192, 16384):
        k = kept(n)
        miss = sum(i not in k for i in test_ids) / max(len(test_ids), 1)
        rows[str(n)] = {
            **vocab_trim_bytes(n),
            "n_kept_ids_built": len(k),
            "n_specials": len(specials),
            "extract_v1_test_token_oov_rate": round(miss, 4),
            "n_test_tokens": len(test_ids),
        }
    report = {
        "train_unique_tokens": len(counts),
        "rows": rows,
        "note": "Coverage and exact byte arithmetic only. No trimmed-tokenizer complete-record rate is claimed.",
    }
    dest = HERE / "results-36b.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

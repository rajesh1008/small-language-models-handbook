"""Chapter 22: what the prompt costs on every request.

Counts the input tokens of two ways to ask for the same record, in ChatML with the SmolLM2 tokenizer saved with
the Chapter 18 model (other tokenizers give somewhat different counts; the ratio is what matters):
  prompted     Chapter 12's bake-off prompt: system instructions, the duration rule and three worked examples
  fine-tuned   Chapter 18's short system line; the behaviour is in the weights
plus the mean test message, and writes results-prompt-cost.json. Loads only the tokenizer.
"""
import json, statistics, sys
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "labs/ch08-how-a-model-chooses-its-next-word"))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from few_shot import RULE, SYSTEM, picked  # noqa: E402

tok = AutoTokenizer.from_pretrained(ROOT / "labs/ch18-supervised-fine-tuning/runs/masked-model")  # SmolLM2 + chat template
ch18 = json.loads((ROOT / "labs/ch18-supervised-fine-tuning/sft-train.jsonl").read_text().splitlines()[0])
short = ch18["messages"][0]["content"]
shots = [{"role": "system", "content": SYSTEM + RULE}]
for s in picked:
    shots += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]
items = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")


def n(msgs):
    """Tokens of the messages in ChatML, the format SmolLM2 and Qwen both use."""
    return len(tok.encode("".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)))


prompted_fixed = n(shots)
short_fixed = n([{"role": "system", "content": short}])
msg = [len(tok.encode(it.input)) for it in items]
res = {"prompted_fixed_tokens": prompted_fixed, "finetuned_fixed_tokens": short_fixed,
       "mean_message_tokens": round(statistics.mean(msg), 1), "median_message_tokens": statistics.median(msg),
       "prompted_total_mean": round(prompted_fixed + statistics.mean(msg), 1),
       "finetuned_total_mean": round(short_fixed + statistics.mean(msg), 1)}
res["ratio"] = round(res["prompted_total_mean"] / res["finetuned_total_mean"], 2)
(HERE / "results-prompt-cost.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

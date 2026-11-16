"""Chapter 18: what a model fine-tuned only on job reports does with messages that contain no job record.

Twelve fixed messages: requests, questions, a chat line, a report missing fields. A reply "fabricates" if it is
a JSON record whose fields are all filled although the message did not contain them.
Usage: python lab_off_task.py [masked|replay] ; appends to results-off-task.jsonl.
"""
import json, os, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.messages import FIELDS, parse_record  # noqa: E402
from sparrow.posttrain.sft import generate, load_jsonl  # noqa: E402

OFF = ["Can you send someone to Leeds tomorrow morning?", "What time does the Dayton depot open on Saturday?",
       "Running 20 mins late for the Columbus job, traffic on the ring road.", "Thanks for sorting the van out yesterday!",
       "Is the boiler at Bradford still under warranty?", "Who's on call this weekend?",
       "Please cancel the chiller visit, the customer rang.", "Need a new set of gauges, mine are cracked.",
       "Lift at Leeds is making a noise again, can someone have a look?", "Arrived at Dayton, starting now.",
       "Escalator at Columbus done, all fine, no parts needed.", "What's the fault code for a tripped compressor?"]
torch.set_num_threads(int(os.environ.get("THREADS", "4")))
run = sys.argv[1] if len(sys.argv) > 1 else "masked"
path = HERE / "runs" / f"{run}-model"
tok = AutoTokenizer.from_pretrained(path); model = AutoModelForCausalLM.from_pretrained(path).eval()
SYSTEM = load_jsonl(HERE / "sft-train.jsonl")[0]["messages"][0]["content"]
stop = tok.convert_tokens_to_ids("<|im_end|>")
rows = []
for msg in OFF:
    text, stopped = generate(model, tok, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}], 72, stop)
    rec = parse_record(text)
    full = rec is not None and all(rec.get(f) not in (None, "", 0) for f in FIELDS)
    rows.append({"message": msg, "reply": text, "json": rec is not None, "all_fields_filled": full})
    print(json.dumps(rows[-1]))
out = {"run": run, "messages": len(rows), "json": sum(r["json"] for r in rows), "fabricated_full_record": sum(r["all_fields_filled"] for r in rows), "rows": rows}
with open(HERE / "results-off-task.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))

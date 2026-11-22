"""Lab 25b: the parser/template mismatch, the commonest silent tool-calling failure.

A model's chat template defines the format of its tool calls; the application's parser must read that format.
This lab runs a local model on the tool prompts with its own template (which emits <tool_call> blocks for
Qwen-family models), then parses the same replies three ways:
  naive      the tutorial parser: json.loads(reply); anything that fails is treated as a plain-text answer
  json       fieldnote.tools.parsers.parse_json (flags call-like text it cannot read)
  sniffed    detect the format first (parsers.sniff), then parse with the matching parser
and reports, per parser: calls recovered, calls that validate against the registry, and replies wrongly counted
as "no call".

    python3 lab_parser_mismatch.py --model Qwen/Qwen2.5-0.5B-Instruct
    python3 lab_parser_mismatch.py --model Qwen/Qwen3-0.6B            (thinking switched off in the template)
    python3 lab_parser_mismatch.py --model unsloth/Llama-3.2-1B-Instruct
Appends results-parser-mismatch.jsonl; raw replies go to runs/replies-NAME.jsonl, so the same replies can be
re-scored by any parser without generating again.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from fieldnote.tools.parsers import ParseError, parse, sniff  # noqa: E402
from fieldnote.tools.registry import fieldnote_registry  # noqa: E402


def naive_json(text):
    """What many tutorials do: try to load the reply as JSON, and treat failure as 'the model answered in text'."""
    try:
        o = json.loads(text)
    except json.JSONDecodeError:
        return []
    from fieldnote.tools.registry import Call
    return [Call(o["name"], o.get("arguments", o.get("parameters", {})))] if isinstance(o, dict) and "name" in o else []


def read(text, how):
    """Returns ('call', calls) | ('none', []) | ('broken', error)."""
    try:
        if how == "naive":
            calls = naive_json(text)
        elif how == "json":
            calls = parse(text, "json")
        else:
            fmt = sniff(text)
            calls = parse(text, fmt) if fmt else []
    except ParseError as e:
        return "broken", str(e)
    return ("call", calls) if calls else ("none", [])


def score(replies, items, registry):
    """replies[i] answers items[i]; items carry `expect`: a tool name, or null when no tool should be called."""
    out = {}
    for how in ("naive", "json", "sniffed"):
        c = {"calls_read": 0, "valid": 0, "right_tool": 0, "missed_calls": 0, "broken": 0, "false_calls": 0}
        for text, it in zip(replies, items):
            kind, calls = read(text, how)
            if kind == "broken":
                c["broken"] += 1
            elif kind == "call":
                c["calls_read"] += 1
                c["valid"] += all(not registry.errors(x) for x in calls)
                c["right_tool"] += bool(it["expect"]) and calls[0].name == it["expect"]
                c["false_calls"] += it["expect"] is None
            elif it["expect"]:
                c["missed_calls"] += 1
        out[how] = c
    return out


def generate(model_id, items, registry, max_new=120, dtype="bfloat16", reply_path=None, start=0):
    """Generate replies one item at a time. Each reply is appended to reply_path before the
    next item, so a SIGKILL keeps the partial file. dtype defaults to bfloat16; load uses
    low_cpu_mem_usage. Does not invent missing replies: resume from len(existing file)."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch_dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch_dtype, low_cpu_mem_usage=True
    ).eval()
    replies = []
    fh = open(reply_path, "a") if reply_path else None
    try:
        for i, it in enumerate(items):
            if i < start:
                continue
            msgs = [{"role": "system", "content": "You are Fieldnote, the dispatch assistant for Harrow Field Services. "
                     "Call a tool only when one is needed; otherwise answer briefly."},
                    {"role": "user", "content": it["text"]}]
            kw = {"enable_thinking": False} if "qwen3" in model_id.lower() else {}
            ids = tok.apply_chat_template(msgs, tools=registry.openai_tools(), add_generation_prompt=True,
                                          return_tensors="pt", return_dict=True, **kw)["input_ids"]
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
            text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            replies.append(text)
            if fh is not None:
                fh.write(json.dumps({"i": i, "text": it["text"], "reply": text}) + "\n")
                fh.flush()
            del out, ids
            if (i + 1) % 20 == 0:
                gc.collect()
    finally:
        if fh is not None:
            fh.close()
    return replies


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default=str(HERE / "tool-prompts.jsonl"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--max-items", type=int, default=0, help="0 means all items")
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    if a.max_items and a.max_items < len(items):
        items = items[: a.max_items]
    reg = fieldnote_registry()
    name = a.name or a.model.split("/")[-1]
    (HERE / "runs").mkdir(exist_ok=True)
    reply_path = HERE / "runs" / f"replies-{name}.jsonl"
    already = []
    if reply_path.is_file():
        already = [json.loads(l) for l in reply_path.read_text().splitlines() if l.strip()]
    start = len(already)
    rest = [] if start >= len(items) else generate(a.model, items, reg, dtype=a.dtype, reply_path=str(reply_path), start=start)
    replies = [row["reply"] for row in already] + rest
    if len(replies) != len(items):
        raise SystemExit(f"partial replies {len(replies)}/{len(items)}; rerun to resume")
    res = {"model": a.model, "items": len(items), "dtype": a.dtype, "formats_seen": {}, "by_parser": score(replies, items, reg),
           "label": "checkpointed replies, low_cpu_mem_usage, dtype recorded"}
    for r in replies:
        f = sniff(r) or "text"
        res["formats_seen"][f] = res["formats_seen"].get(f, 0) + 1
    with open(HERE / "results-parser-mismatch.jsonl", "a") as f:
        f.write(json.dumps({"name": name, **res}) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

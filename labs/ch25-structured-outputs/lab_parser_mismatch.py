"""Lab 25b: the parser/template mismatch, the commonest silent tool-calling failure.

A model's chat template defines the format of its tool calls; the application's parser must read that format.
This lab runs a local model on the tool prompts with its own template (which emits <tool_call> blocks for
Qwen-family models), then parses the same replies three ways:
  naive      the tutorial parser: json.loads(reply); anything that fails is treated as a plain-text answer
  json       fieldnote.tools.parsers.parse_json (flags call-like text it cannot read)
  sniffed    detect the format first (parsers.sniff), then parse with the matching parser
and reports, per parser: calls recovered, calls that validate against the registry, and replies wrongly counted
as "no call".

    python3 lab_parser_mismatch.py --model Qwen/Qwen2.5-0.5B-Instruct --prompts tool-prompts.jsonl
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


def generate(model_id, items, registry, max_new=120):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    replies = []
    for it in items:
        msgs = [{"role": "system", "content": "You are Fieldnote, the dispatch assistant for Harrow Field Services. "
                 "Call a tool only when one is needed; otherwise answer briefly."},
                {"role": "user", "content": it["text"]}]
        ids = tok.apply_chat_template(msgs, tools=registry.openai_tools(), add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False)
        replies.append(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return replies


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default=str(HERE / "tool-prompts.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results-parser-mismatch.json"))
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in Path(a.prompts).read_text().splitlines() if l.strip()]
    reg = fieldnote_registry()
    replies = generate(a.model, items, reg)
    (HERE / "replies-parser-mismatch.jsonl").write_text("".join(json.dumps({"text": it["text"], "reply": r}) + "\n"
                                                                for it, r in zip(items, replies)))
    res = {"model": a.model, "items": len(items), "formats_seen": {}, "by_parser": score(replies, items, reg)}
    for r in replies:
        f = sniff(r) or "text"
        res["formats_seen"][f] = res["formats_seen"].get(f, 0) + 1
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

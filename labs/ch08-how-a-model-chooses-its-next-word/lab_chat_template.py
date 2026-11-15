"""Chapter 8 lab 8b: the same request with the right template, no template, and the wrong one.

Ollama's raw mode sends our string to the model exactly as written, so we control the template.
Needs `ollama serve`.
"""
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.messages import make_messages, parse_record, score  # noqa: E402
from extract_prompt import SYSTEM  # noqa: E402

MODEL, MSGS = "qwen3-0.6b-local", make_messages(20)

TEMPLATES = {
    "Qwen3 template (ChatML)": ("<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n"
                                "<|im_start|>assistant\n<think>\n\n</think>\n\n"),
    "no template (plain text)": "{s}\n\n{u}\n",
    "Llama 3 template": ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{s}<|eot_id|>"
                         "<|start_header_id|>user<|end_header_id|>\n\n{u}<|eot_id|>"
                         "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    "ChatML, thinking left on": ("<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n"
                                 "<|im_start|>assistant\n"),
}


def raw(prompt, n=200):
    body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False,
            "options": {"temperature": 0, "num_predict": n, "seed": 1, "num_thread": 2}}
    req = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    return d["response"], d["eval_count"]


if __name__ == "__main__":
    print(f"{'template':<27}{'valid JSON':>11}{'all 5 right':>12}{'field acc':>10}{'mean tokens':>12}")
    for name, t in TEMPLATES.items():
        valid = perfect = fields = toks = 0
        first = None
        for m in MSGS:
            reply, n = raw(t.format(s=SYSTEM, u=m["text"]))
            rec = parse_record(reply)
            s = score(rec, m["truth"])
            valid, perfect, fields, toks = valid + (rec is not None), perfect + all(s.values()), fields + sum(s.values()), toks + n
            first = first or reply
        print(f"{name:<27}{valid:>8}/20{perfect:>9}/20{fields / 100:>10.0%}{toks / 20:>12.0f}", flush=True)
        print("    first reply:", repr(" ".join(first.split())[:150]))

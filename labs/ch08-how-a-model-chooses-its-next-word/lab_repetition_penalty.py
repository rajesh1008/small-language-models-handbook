"""Chapter 8 lab: a repetition penalty that 'improves' prose and breaks structured output.

Runs Fieldnote's extraction prompt on 20 technician messages through Ollama at temperature 0 with
four repetition penalties, then recovers with a JSON schema constraint. Needs `ollama serve`.
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.messages import FIELDS, make_messages, parse_record, score  # noqa: E402
from extract_prompt import SYSTEM  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-0.6b-local"
MSGS = make_messages(20)
SCHEMA = {"type": "object", "properties": {"equipment": {"type": "string"}, "depot": {"type": "string"},
          "fault_code": {"type": "string"}, "minutes": {"type": "integer"}, "part": {"type": "string"}},
          "required": list(FIELDS)}


def ask(text, options, fmt=None):
    body = {"model": MODEL, "stream": False, "think": False, "options": {"temperature": 0, "seed": 1, **options},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["message"]["content"]


RUNS = [("penalty 1.0 (off)", {"repeat_penalty": 1.0}, None),
        ("penalty 1.1", {"repeat_penalty": 1.1}, None),
        ("penalty 1.3", {"repeat_penalty": 1.3}, None),
        ("penalty 1.8", {"repeat_penalty": 1.8}, None),
        ("penalty 1.8 + schema", {"repeat_penalty": 1.8}, SCHEMA),
        ("penalty 1.0 + schema", {"repeat_penalty": 1.0}, SCHEMA)]
if __name__ != "__main__":
    RUNS = []
else:
    print(f"model {MODEL}, {len(MSGS)} messages, temperature 0")
    print(f"{'setting':<22}{'valid JSON':>11}{'all 5 right':>12}{'field acc':>10}{'sec':>6}")
for name, opts, fmt in RUNS:
    t0, valid, perfect, fields, example = time.time(), 0, 0, 0, None
    for m in MSGS:
        reply = ask(m["text"], opts, fmt)
        rec = parse_record(reply)
        s = score(rec, m["truth"])
        valid += rec is not None
        perfect += all(s.values())
        fields += sum(s.values())
        if rec is None and example is None:
            example = reply
    print(f"{name:<22}{valid:>8}/20{perfect:>9}/20{fields / (5 * len(MSGS)):>10.0%}{time.time() - t0:>6.0f}", flush=True)
    if example:
        print("    first invalid reply:", repr(example[:160]))

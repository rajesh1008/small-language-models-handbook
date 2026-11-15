"""Chapter 8: which fields fail, and what a penalised reply looks like (diagnosis for the lab)."""
import collections
from lab_repetition_penalty import MSGS, SCHEMA, ask, parse_record, score, FIELDS

for name, opts, fmt in [("penalty 1.0 + schema", {"repeat_penalty": 1.0}, SCHEMA),
                        ("penalty 1.3", {"repeat_penalty": 1.3}, None)]:
    acc, shown = collections.Counter(), 0
    for m in MSGS:
        reply = ask(m["text"], opts, fmt)
        s = score(parse_record(reply), m["truth"])
        acc.update(f for f in FIELDS if s[f])
        if not all(s.values()) and shown < 2:
            shown += 1
            print(f"[{name}] message: {m['text']}\n    reply: {' '.join(reply.split())}\n    wrong: {[f for f in FIELDS if not s[f]]}")
    print(f"[{name}] per-field accuracy:", {f: f"{acc[f]}/20" for f in FIELDS}, "\n")

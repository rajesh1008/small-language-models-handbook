"""Chapter 9: Fieldnote's extraction preset through fieldnote.clients.ollama_client, timed.
Gives the scoreboard its first latency percentiles (40 messages, 2 CPU threads, shared machine)."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs" / "ch08-how-a-model-chooses-its-next-word"))
from few_shot import RULE, SYSTEM, TEST, picked  # noqa: E402
from lab_repetition_penalty import SCHEMA  # noqa: E402

from fieldnote.clients.ollama_client import chat  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402

msgs0 = [{"role": "system", "content": SYSTEM + RULE}]
for s in picked:
    msgs0 += [{"role": "user", "content": s["text"]}, {"role": "assistant", "content": json.dumps(s["truth"])}]
times, ok, attempts = [], 0, 0
for m in TEST:
    r = chat("qwen3-0.6b-local", msgs0 + [{"role": "user", "content": m["text"]}], fmt=SCHEMA, timeout=30, retries=2,
             options={"temperature": 0, "seed": 1, "repeat_penalty": 1.0, "num_thread": 2, "num_ctx": 2048})
    times.append(r.total_s)
    attempts += r.attempts
    ok += all(score(parse_record(r.text), m["truth"]).values())
q = statistics.quantiles(times, n=20)
print(f"complete records {ok}/40; latency p50 {statistics.median(times):.2f} s, p95 {q[18]:.2f} s, "
      f"max {max(times):.2f} s; attempts {attempts}")

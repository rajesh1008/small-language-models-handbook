"""Replay a finished run's JSONL log through Chapter 16's Monitor alert rules.
Usage: python replay_monitor.py pilot-30m"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from sparrow.train.monitor import Monitor  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "pilot-30m"
rows = [json.loads(l) for l in (HERE / "runs" / f"{name}.jsonl").read_text().splitlines() if l.strip()]
m = Monitor(window=10)
fired = []
for r in rows:
    for a in m.log(r):
        fired.append(a)
        print(a)
out = f"{name}: {len(rows)} log rows replayed, {len(fired)} alerts"
print(out)
with open(HERE / "results-monitor.txt", "a") as f:
    f.write(out + "\n" + "".join(a + "\n" for a in fired))

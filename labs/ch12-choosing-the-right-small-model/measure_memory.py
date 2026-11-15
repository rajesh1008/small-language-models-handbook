"""Chapter 12: resident memory per candidate, measured on its own.

bakeoff.py reads `ollama ps` after each model's run, but on a shared machine another request can unload
the model first, and the reading comes back empty. This script loads each model with one short request
at the bake-off's context length, reads its size from /api/ps immediately, and fills the gaps in
bakeoff.json (it never overwrites a reading the bake-off made).
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
API = "http://localhost:11434"


def call(path, body=None):
    req = urllib.request.Request(API + path, json.dumps(body).encode() if body else None,
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def resident_mb(name, tries=5):
    for _ in range(tries):
        call("/api/generate", {"model": name, "prompt": "Reply with OK.", "stream": False, "keep_alive": "5m",
                               "options": {"num_ctx": 2048, "num_predict": 1, "num_thread": 2}})
        for m in call("/api/ps")["models"]:
            if m["name"].removesuffix(":latest") == name:
                return round(m["size"] / 1e6)
        time.sleep(2)
    return None


S = json.loads((HERE / "bakeoff.json").read_text())
for name in sys.argv[1:] or list(S):
    if name in S and S[name].get("resident_mb") is None:
        S[name]["resident_mb"] = resident_mb(name)
        S[name]["memory_source"] = "measure_memory.py"
        print(f"{name}: {S[name]['resident_mb']} MB", flush=True)
(HERE / "bakeoff.json").write_text(json.dumps(S, indent=2))

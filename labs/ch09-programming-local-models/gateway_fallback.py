"""Chapter 9: a gateway that falls back, and what falling back costs.

Primary: llama-server (qwen2.5-0.5b) on :8091, reached through fault_proxy.py so we can break it.
Fallback: Ollama's OpenAI-compatible /v1 endpoint (qwen3-0.6b-local).
Scenario 1: the primary's port is dead.  Scenario 2: the primary stalls (every request hangs 30 s).
For each, 10 routing requests: who answered, how long it took, and whether the label was valid.
"""
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.gateway import Gateway, Provider  # noqa: E402
from fieldnote.messages import make_messages  # noqa: E402

HERE = Path(__file__).parent
LABELS = {"refrigeration", "electrical", "lifts", "controls"}
SYSTEM = ("Route the technician's message to one team. Answer with exactly one lower-case word: "
          "refrigeration, electrical, lifts or controls.")
JOBS = make_messages(10, seed=31)


def providers(primary_base, primary_timeout):
    return [Provider("llama-server qwen2.5-0.5b", primary_base, "qwen2.5-0.5b", timeout=primary_timeout, retries=1),
            Provider("ollama qwen3-0.6b", "http://127.0.0.1:11434/v1", "qwen3-0.6b-local", timeout=120, retries=1,
                     params={"reasoning_effort": "none"})]


def run(title, gw):
    print(f"\n== {title}")
    secs, valid, who, lifts = [], 0, {}, 0
    for i, job in enumerate(JOBS):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": job["text"]}]
        r = gw.chat(msgs, temperature=0, max_tokens=8)
        label = r.text.strip().strip(".").lower()
        valid += label in LABELS
        lifts += ("lift" in job["truth"]["equipment"] or "escalator" in job["truth"]["equipment"]) and label == "lifts"
        who[r.provider] = who.get(r.provider, 0) + 1
        secs.append(r.seconds)
        trail = " -> ".join(f"{n.split()[0]}:{s}" + (f" ({t:.1f} s)" if t else "") for n, s, t in r.attempts)
        print(f"  req {i + 1:>2}  {r.seconds:6.2f} s  {label[:14]:<14} {trail}")
    print(f"  answered by {who}; valid labels {valid}/10; lift jobs routed to lifts {lifts}/5; median {statistics.median(secs):.2f} s, max {max(secs):.2f} s")


if __name__ == "__main__":
    run("healthy primary (direct)", Gateway(providers("http://127.0.0.1:8091/v1", 5)))
    run("scenario 1: primary port dead", Gateway(providers("http://127.0.0.1:8097/v1", 5), trip_after=3, cool_off=60))
    proxy = subprocess.Popen([sys.executable, str(HERE / "fault_proxy.py"), "--port", "8099", "--fail", "0",
                              "--stall", "1.0", "--seed", "7"])
    time.sleep(1.5)
    try:
        run("scenario 2a: primary stalls, no gateway timeout worth the name (60 s), no breaker",
            Gateway(providers("http://127.0.0.1:8099/v1", 60), trip_after=10**6)) if "--slow" in sys.argv else None
        run("scenario 2b: primary stalls, 3 s timeout, breaker trips after 3 failures",
            Gateway(providers("http://127.0.0.1:8099/v1", 3), trip_after=3, cool_off=60))
    finally:
        proxy.terminate()
        proxy.wait()

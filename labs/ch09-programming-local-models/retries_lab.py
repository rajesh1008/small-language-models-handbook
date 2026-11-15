"""Chapter 9: what retries buy against an unreliable server, and what they cost.

Starts fault_proxy.py (30% of requests get HTTP 503, 10% stall for 30 s) in front of llama-server
on :8091, then sends 40 short requests per policy. Needs llama-server serving qwen2.5-0.5b.
"""
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fieldnote.clients.gateway import Gateway, Provider  # noqa: E402

HERE = Path(__file__).parent
MSGS = [{"role": "user", "content": "Reply with the single word OK."}]
POLICIES = [("no timeout, no retry", 120.0, 0), ("timeout 5 s, no retry", 5.0, 0),
            ("timeout 5 s, 1 retry", 5.0, 1), ("timeout 5 s, 3 retries", 5.0, 3)]

print(f"{'policy':<24}{'success':>9}{'p50 s':>7}{'p95 s':>7}{'max s':>7}{'requests sent':>15}")
for name, timeout, retries in POLICIES:
    proxy = subprocess.Popen([sys.executable, str(HERE / "fault_proxy.py"), "--port", "8099",
                              "--fail", "0.3", "--stall", "0.1", "--seed", "7"])
    time.sleep(1.5)
    try:
        ok, times, sent = 0, [], 0
        for i in range(40):
            gw = Gateway([Provider("local-qwen2.5", "http://127.0.0.1:8099/v1", "qwen2.5-0.5b",
                                   timeout=timeout, retries=retries)], trip_after=10**6)
            t0 = time.perf_counter()
            try:
                r = gw.chat(MSGS, max_tokens=4, temperature=0)
                ok += 1
                sent += len(r.attempts)
            except RuntimeError as e:
                sent += str(e).count("local-qwen2.5")
            times.append(time.perf_counter() - t0)
        q = statistics.quantiles(times, n=20)
        print(f"{name:<24}{ok:>6}/40{statistics.median(times):>7.2f}{q[18]:>7.2f}{max(times):>7.2f}{sent:>15}", flush=True)
    finally:
        proxy.terminate()
        proxy.wait()

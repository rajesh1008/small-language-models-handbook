"""Chapter 7 lab 7b recovery: on a contended machine, does using fewer threads help decode?"""
import json
import subprocess
import urllib.request

URL = "http://127.0.0.1:11434/api/generate"
PROMPT = "The chiller trips on start. Fault code E24. Contactor replaced. " * 4 + "\nSummary:"
print(subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip())
print(f"{'threads':>7} {'prefill tok/s':>14} {'decode tok/s':>13}")
for threads in [8, 4, 2, 1]:
    body = {"model": "qwen3-0.6b-local", "prompt": PROMPT, "raw": True, "stream": False, "think": False,
            "options": {"num_ctx": 2048, "num_predict": 24, "temperature": 0, "seed": 0, "num_thread": threads}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    print(f"{threads:>7} {r['prompt_eval_count'] / (r['prompt_eval_duration'] / 1e9):>14.1f} "
          f"{r['eval_count'] / (r['eval_duration'] / 1e9):>13.1f}", flush=True)
print(subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip())

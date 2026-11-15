"""Chapter 7 lab: measure prefill, decode and memory of a real local runtime (Ollama) and
compare them with the chapter's arithmetic.  Requires `ollama serve` and the Chapter 2 model.

python measure_runtime.py                 # prompt-length sweep at num_ctx 4096
python measure_runtime.py --memory        # resident memory at several context sizes
"""
import json
import subprocess
import sys
import time
import urllib.request

MODEL = "qwen3-0.6b-local"
URL = "http://127.0.0.1:11434/api/generate"
FILLER = "The chiller trips on start. Fault code E24. Contactor replaced. "  # ~16 tokens


def generate(prompt, num_ctx, num_predict=64):
    body = {"model": MODEL, "prompt": prompt, "raw": True, "stream": False, "think": False,
            "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0,
                        "seed": 0, "num_thread": 8}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def runner_rss_mib():
    out = subprocess.run(["ps", "-eo", "rss,args"], capture_output=True, text=True).stdout
    rss = [int(line.split()[0]) for line in out.splitlines() if "ollama runner" in line or "llama-server" in line]
    return max(rss) / 1024 if rss else float("nan")


def stop():
    subprocess.run(["ollama", "stop", MODEL], capture_output=True)
    time.sleep(2)


if "--memory" in sys.argv:
    print(f"{'num_ctx':>8} {'runner RSS MiB':>15}")
    for ctx in [2048, 8192, 32768]:
        stop()
        generate("Work order", ctx, num_predict=1)
        print(f"{ctx:>8,} {runner_rss_mib():>15.0f}")
    stop()
    sys.exit()

generate("warm up", 4096, num_predict=1)
print(f"{'prompt tok':>10} {'prefill s':>10} {'prefill tok/s':>14} {'decode tok/s':>13} {'TTFT share':>11}")
for repeats in [4, 32, 128]:
    r = generate(FILLER * repeats + "\nSummary:", 4096)
    pe, pd = r["prompt_eval_count"], r["prompt_eval_duration"] / 1e9
    ec, ed = r["eval_count"], r["eval_duration"] / 1e9
    print(f"{pe:>10} {pd:>10.2f} {pe / pd:>14.1f} {ec / ed:>13.1f} {pd / (pd + ed):>10.0%}")
stop()

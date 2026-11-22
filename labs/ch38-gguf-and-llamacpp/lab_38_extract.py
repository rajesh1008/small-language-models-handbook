#!/usr/bin/env python3
"""Score extract-v1 (frozen test, n=62) on named Fieldnote GGUFs via llama-server.

Does not start or stop the existing ollama serve process. Uses a local llama-server
on 127.0.0.1:8742 and kills only the pid it started. Do not invent numbers.
"""
from __future__ import annotations

import json, os, resource, signal, statistics, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from sparrow.posttrain.sft import load_jsonl  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
PORT = int(os.environ.get("LLAMA_SERVER_PORT", "8742"))
THREADS = int(os.environ.get("THREADS", "3"))
SYSTEM = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
ITEMS = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
SCHEMA = {
    "type": "object",
    "properties": {
        "equipment": {"type": "string"},
        "depot": {"type": "string"},
        "fault_code": {"type": "string"},
        "minutes": {"type": "integer"},
        "part": {"type": "string"},
    },
    "required": ["equipment", "depot", "fault_code", "minutes", "part"],
    "additionalProperties": False,
}


def log(msg: str) -> None:
    print(msg, flush=True)


def valid_json(text: str) -> bool:
    s = text.strip()
    if "```" in s:
        parts = s.split("```")
        s = parts[1] if len(parts) > 1 else s
        if s.lstrip().lower().startswith("json"):
            s = s[4:]
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        return False
    try:
        json.loads(s[start : end + 1])
        return True
    except Exception:
        return False


def start_server(gguf: Path) -> tuple[subprocess.Popen, str]:
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [
        str(SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT),
        "-t", str(THREADS), "-ngl", "0", "-c", "2048", "--temp", "0",
        "--no-jinja", "--log-disable",
    ]
    log("start " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    url = f"http://127.0.0.1:{PORT}"
    for _ in range(80):
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited {proc.returncode} before ready")
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return proc, url
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise SystemExit("llama-server did not become ready")


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def complete(url: str, prompt: str, grammar: bool) -> tuple[str, float]:
    body = {
        "prompt": prompt,
        "n_predict": 72,
        "temperature": 0,
        "stop": ["<|im_end|>"],
        "stream": False,
    }
    if grammar:
        body["json_schema"] = SCHEMA
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/completion", data, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    text = d.get("content") or d.get("response") or ""
    return text, time.perf_counter() - t0


def run_one(gguf: Path, grammar: bool) -> dict:
    proc, url = start_server(gguf)
    rows = []
    try:
        for it in ITEMS:
            prompt = (
                f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{it.input}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            text, sec = complete(url, prompt, grammar)
            rec = parse_record(text)
            det = score(rec, it.truth)
            rows.append({
                "id": it.id,
                "output": text,
                "complete": float(all(det.values())),
                "fields": {k: float(v) for k, v in det.items()},
                "valid_json": float(valid_json(text)),
                "seconds": sec,
            })
            if len(rows) % 10 == 0:
                log(f"  {gguf.name} grammar={grammar} {len(rows)}/{len(ITEMS)}")
    finally:
        stop_server(proc)
    n = len(rows)
    lat = sorted(x["seconds"] for x in rows)
    fields = {}
    if rows:
        for k in rows[0]["fields"]:
            fields[k] = round(sum(x["fields"][k] for x in rows) / n, 3)
    summ = {
        "gguf": str(gguf),
        "bytes": gguf.stat().st_size,
        "grammar": grammar,
        "threads": THREADS,
        "n": n,
        "complete": round(sum(x["complete"] for x in rows) / n, 3) if n else None,
        "n_correct": int(sum(x["complete"] for x in rows)),
        "valid_json": round(sum(x["valid_json"] for x in rows) / n, 3) if n else None,
        "fields": fields,
        "p50_s": round(statistics.median(lat), 3) if lat else None,
        "p95_s": round(lat[max(int(0.95 * len(lat)) - 1, 0)], 3) if lat else None,
        "mean_s": round(statistics.mean(lat), 3) if lat else None,
        "peak_rss_gb_script": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
    }
    return {"summary": summ, "rows": rows}


def main() -> int:
    runs_dir = HERE / "runs"
    jobs = [
        (runs_dir / "masked-135m-f16.gguf", False),
        (runs_dir / "masked-135m-q8_0.gguf", False),
        (runs_dir / "masked-135m-q4_k_m.gguf", False),
        (runs_dir / "masked-135m-q8_0.gguf", True),
    ]
    results = []
    t0 = time.time()
    for gguf, grammar in jobs:
        if not gguf.is_file():
            results.append({"summary": {"gguf": str(gguf), "status": "missing"}, "rows": []})
            continue
        log(f"=== {gguf.name} grammar={grammar} ===")
        results.append(run_one(gguf, grammar))
        log(json.dumps(results[-1]["summary"], indent=2))
    out = {
        "when": time.strftime("%Y-%m-%d %H:%M IST", time.localtime()),
        "protocol": (
            "llama-server b12426, 127.0.0.1:8742, ngl 0, THREADS=3, temp 0, n_predict 72, "
            "stop <|im_end|>, no-jinja, extract-v1 test n=62, same system prompt as Chapter 18 SFT. "
            "Grammar-on uses a five-key JSON schema in the completion request. "
            "Not a Chapter 25 number, not a copied 0.677."
        ),
        "binary": str(SERVER),
        "wall_s": round(time.time() - t0, 1),
        "runs": [r["summary"] for r in results],
    }
    (HERE / "results-38-extract.json").write_text(json.dumps(out, indent=2) + "\n")
    for r, rec in zip(results, ("f16", "q8_0", "q4_k_m", "q8_0-grammar")):
        (HERE / f"items-38-{rec}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in r["rows"])
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

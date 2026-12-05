#!/usr/bin/env python3
"""Merge the r8 LoRA, convert to q8_0 GGUF, serve it, and score extract-v1 (62 items).

Prefers a user-local Ollama binary (often at /home/box/tools/ollama/bin/ollama, even when
it is not on PATH). If Ollama cannot be started, falls back to llama-server from the same
tree. Writes results-r8-q8.json and items-serve-r8-q8.jsonl. Not a target measurement until
this script actually runs.
"""
from __future__ import annotations

import json, os, shutil, signal, statistics, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from sparrow.posttrain.sft import load_jsonl  # noqa: E402

OLLAMA_BIN = shutil.which("ollama") or "/home/box/tools/ollama/bin/ollama"
LLAMA_CPP = Path(os.environ.get("LLAMA_CPP", "/home/box/tools/llamaconv/llama.cpp-b12426"))
CONVERT = LLAMA_CPP / "convert_hf_to_gguf.py"
LLAMA_SERVER = Path("/home/box/tools/ollama/lib/ollama/llama-server")
HOST = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
BASE = f"http://{HOST}"
NAME = "fieldnote-smol135m-lora-r8-q8"
TEMPLATE = ('{{- range .Messages }}<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}'
            '<|im_start|>assistant\n')
THREADS = int(os.environ.get("THREADS", "3"))
started_pids: list[int] = []


def log(msg: str) -> None:
    print(msg, flush=True)


def pytorch_r8_complete() -> float | None:
    path = HERE / "results-lora.jsonl"
    if not path.is_file():
        return None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("run") == "r8":
            return float(row["complete"])
    return None


def ensure_merged() -> Path:
    out = HERE / "runs" / "r8-merged"
    if (out / "config.json").is_file():
        log(f"reuse merged directory {out}")
        return out
    adapter = HERE / "runs" / "r8-adapter.pt"
    if not adapter.is_file():
        raise SystemExit(f"missing {adapter}")
    log("merging r8 adapter into the 135M base")
    subprocess.run(
        [sys.executable, str(HERE / "export_adapter.py"), "merged", "r8",
         "--base", "HuggingFaceTB/SmolLM2-135M", "--rank", "8", "--alpha", "16",
         "--out", str(out)],
        check=True,
    )
    return out


def ensure_gguf(merged: Path) -> Path:
    gguf = HERE / "runs" / "r8-q8_0.gguf"
    if gguf.is_file() and gguf.stat().st_size > 1_000_000:
        log(f"reuse {gguf} ({gguf.stat().st_size} bytes)")
        return gguf
    if not CONVERT.is_file():
        raise SystemExit(f"missing converter {CONVERT}")
    env = {**os.environ, "PYTHONPATH": str(LLAMA_CPP / "gguf-py") + os.pathsep + env_py()}
    log(f"converting {merged} to q8_0 GGUF")
    t0 = time.time()
    subprocess.run(
        [sys.executable, str(CONVERT), str(merged), "--outtype", "q8_0", "--outfile", str(gguf)],
        check=True, env={**os.environ, "PYTHONPATH": str(LLAMA_CPP / "gguf-py")},
    )
    log(f"convert done in {time.time() - t0:.1f}s, {gguf.stat().st_size} bytes")
    return gguf


def env_py() -> str:
    return os.environ.get("PYTHONPATH", "")


def ollama_up() -> bool:
    try:
        urllib.request.urlopen(f"{BASE}/api/tags", timeout=2).read()
        return True
    except Exception:
        return False


def start_ollama() -> str:
    if ollama_up():
        return "existing"
    if not Path(OLLAMA_BIN).is_file():
        raise FileNotFoundError(OLLAMA_BIN)
    models = HERE / "runs" / "ollama-models"
    models.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OLLAMA_HOST": HOST, "OLLAMA_MODELS": str(models),
           "PATH": str(Path(OLLAMA_BIN).parent) + os.pathsep + os.environ.get("PATH", "")}
    log(f"starting {OLLAMA_BIN} serve on {HOST}")
    proc = subprocess.Popen([OLLAMA_BIN, "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    started_pids.append(proc.pid)
    for _ in range(40):
        if ollama_up():
            return "started"
        if proc.poll() is not None:
            raise SystemExit(f"ollama serve exited {proc.returncode}")
        time.sleep(0.5)
    raise SystemExit("ollama serve did not become ready")


def cleanup() -> None:
    for pid in started_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def create_ollama(gguf: Path) -> None:
    mf = HERE / "runs" / "Modelfile-r8-q8"
    mf.write_text(f'FROM {gguf}\nTEMPLATE """{TEMPLATE}"""\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n')
    env = {**os.environ, "OLLAMA_HOST": HOST,
           "PATH": str(Path(OLLAMA_BIN).parent) + os.pathsep + os.environ.get("PATH", "")}
    subprocess.run([OLLAMA_BIN, "create", NAME, "-f", str(mf)], check=True, env=env)


def score_ollama() -> tuple[list[dict], dict]:
    from fieldnote.clients.ollama_client import chat
    system = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
    rows = []
    for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test"):
        r = chat(NAME, [{"role": "system", "content": system}, {"role": "user", "content": it.input}],
                 think=None, options={"temperature": 0, "num_predict": 72, "num_thread": THREADS, "seed": 1},
                 base=BASE, timeout=600)
        det = score(parse_record(r.text), it.truth)
        rows.append({"id": it.id, "output": r.text, "score": float(all(det.values())),
                     "fields": {k: float(v) for k, v in det.items()}, "seconds": r.total_s})
    return rows, summarise(rows)


def start_llama_server(gguf: Path) -> str:
    if not LLAMA_SERVER.is_file():
        raise FileNotFoundError(LLAMA_SERVER)
    port = int(os.environ.get("LLAMA_SERVER_PORT", "8742"))
    log(f"starting llama-server {LLAMA_SERVER} on 127.0.0.1:{port}")
    proc = subprocess.Popen(
        [str(LLAMA_SERVER), "-m", str(gguf), "--port", str(port), "--host", "127.0.0.1",
         "-t", str(THREADS), "--temp", "0", "-c", "2048"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    started_pids.append(proc.pid)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return url
        except Exception:
            if proc.poll() is not None:
                raise SystemExit(f"llama-server exited {proc.returncode}")
            time.sleep(0.5)
    raise SystemExit("llama-server did not become ready")


def score_llama_server(url: str) -> tuple[list[dict], dict]:
    system = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
    rows = []
    for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test"):
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n"
                  f"<|im_start|>user\n{it.input}<|im_end|>\n"
                  f"<|im_start|>assistant\n")
        body = json.dumps({"prompt": prompt, "n_predict": 72, "temperature": 0,
                           "stop": ["<|im_end|>"], "stream": False}).encode()
        req = urllib.request.Request(url + "/completion", body, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as resp:
            d = json.loads(resp.read())
        text = d.get("content") or d.get("response") or ""
        det = score(parse_record(text), it.truth)
        rows.append({"id": it.id, "output": text, "score": float(all(det.values())),
                     "fields": {k: float(v) for k, v in det.items()},
                     "seconds": time.perf_counter() - t0})
    return rows, summarise(rows)


def summarise(rows: list[dict]) -> dict:
    lat = sorted(x["seconds"] for x in rows)
    return {
        "complete": round(sum(x["score"] for x in rows) / len(rows), 3),
        "n": len(rows),
        "n_correct": int(sum(x["score"] for x in rows)),
        "p50_s": round(statistics.median(lat), 2) if lat else None,
        "p95_s": round(lat[max(int(0.95 * len(lat)) - 1, 0)], 2) if lat else None,
    }


def main() -> int:
    pytorch = pytorch_r8_complete()
    t0 = time.time()
    merged = ensure_merged()
    gguf = ensure_gguf(merged)
    backend = None
    rows = None
    summ = None
    try:
        try:
            how = start_ollama()
            create_ollama(gguf)
            rows, summ = score_ollama()
            backend = f"ollama ({how} serve, {OLLAMA_BIN})"
        except Exception as e:
            log(f"Ollama path failed ({type(e).__name__}: {e}); falling back to llama-server")
            cleanup()
            started_pids.clear()
            url = start_llama_server(gguf)
            rows, summ = score_llama_server(url)
            backend = f"llama-server ({LLAMA_SERVER})"
    finally:
        cleanup()
    out = {
        "run": "r8-q8_0-served",
        "backend": backend,
        "gguf": str(gguf),
        "gguf_mb": round(gguf.stat().st_size / 1e6, 1),
        "pytorch_merged_complete": pytorch,
        "served_complete": summ["complete"],
        "n": summ["n"],
        "n_correct": summ["n_correct"],
        "p50_s": summ["p50_s"],
        "p95_s": summ["p95_s"],
        "threads": THREADS,
        "wall_seconds": round(time.time() - t0, 1),
        "label": "served q8_0 GGUF of merged r8 vs PyTorch merged r8 on extract-v1 (62 items)",
    }
    (HERE / "items-serve-r8-q8.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    (HERE / "results-r8-q8.json").write_text(json.dumps(out, indent=2) + "\n")
    log(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

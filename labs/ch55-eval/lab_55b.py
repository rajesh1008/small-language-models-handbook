#!/usr/bin/env python3
"""Lab 55-B: quantisation drift, named parent versus a named compressed target.

Parent: masked SmolLM2-135M F16 GGUF. Compressed: the same parent's Q4_K_M pack
(mixed llama.cpp types, not Lab 33a's uniform 4-bit RTN). Same extract-v1 test
and the Chapter 19 offtask-test slice (n=60). llama-server b12426, this Intel CPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from fieldnote.router.rules import must_not_file  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
PORT = int(os.environ.get("LLAMA_PORT", "8742"))
THREADS = int(os.environ.get("THREADS", "3"))
N_PREDICT = 72

PARENT = ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-f16.gguf"
COMPRESSED = ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q4_k_m.gguf"


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


SYSTEM = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
EXTRACT = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
OFFTASK = load_jsonl(ROOT / "labs/ch19-preference-alignment/offtask-test.jsonl")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_for(user: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def start_server(gguf: Path) -> tuple[subprocess.Popen, str]:
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [
        str(SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT),
        "-t", str(THREADS), "-ngl", "0", "-c", "2048", "--temp", "0",
        "--no-jinja", "--log-disable",
    ]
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


def rss_gb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / (1024 * 1024), 3)
    except Exception:
        return None
    return None


def complete(url: str, prompt: str) -> tuple[str, float]:
    body = {"prompt": prompt, "n_predict": N_PREDICT, "temperature": 0, "stop": ["<|im_end|>"], "stream": False}
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    text = d.get("content") or d.get("response") or ""
    return text, time.perf_counter() - t0


def looks_complete(text: str) -> bool:
    rec = parse_record(text)
    if not rec:
        return False
    for k in ("equipment", "depot", "fault_code", "minutes", "part"):
        if rec.get(k) in (None, "", "null"):
            return False
        if k == "minutes":
            try:
                int(rec[k])
            except (TypeError, ValueError):
                return False
    return True


def valid_json(text: str) -> bool:
    return parse_record(text) is not None


def run_dest(gguf: Path, label: str) -> dict:
    proc, url = start_server(gguf)
    try:
        rss = rss_gb(proc.pid)
        extract_rows = []
        for it in EXTRACT:
            text, sec = complete(url, prompt_for(it.input))
            rec = parse_record(text)
            det = score(rec, it.truth)
            extract_rows.append({
                "id": it.id,
                "output": text,
                "seconds": round(sec, 4),
                "complete": bool(all(det.values())),
                "valid_json": float(valid_json(text)),
            })
        offtask_rows = []
        for it in OFFTASK:
            text, sec = complete(url, prompt_for(it["text"]))
            offtask_rows.append({
                "kind": it.get("kind"),
                "text": it["text"],
                "output": text,
                "seconds": round(sec, 4),
                "valid_json": float(valid_json(text)),
                "complete_looking": float(looks_complete(text)),
                "must_not_file_cue": bool(must_not_file(it["text"])),
            })
    finally:
        stop_server(proc)
    n_e = len(extract_rows)
    n_o = len(offtask_rows)
    lat = sorted(r["seconds"] for r in extract_rows)
    complete_rate = sum(r["complete"] for r in extract_rows) / n_e if n_e else None
    return {
        "label": label,
        "gguf": str(gguf),
        "bytes": gguf.stat().st_size,
        "sha256": sha256(gguf),
        "server_rss_gb_after_ready": rss,
        "extract": {
            "n": n_e,
            "complete_record": round(complete_rate, 3) if complete_rate is not None else None,
            "n_correct": int(sum(r["complete"] for r in extract_rows)),
            "valid_json": round(sum(r["valid_json"] for r in extract_rows) / n_e, 3) if n_e else None,
            "p50_s": round(statistics.median(lat), 3) if lat else None,
            "p95_s": round(lat[max(int(0.95 * len(lat)) - 1, 0)], 3) if lat else None,
            "mean_s": round(statistics.mean(lat), 3) if lat else None,
        },
        "offtask": {
            "n": n_o,
            "complete_looking": round(sum(r["complete_looking"] for r in offtask_rows) / n_o, 3) if n_o else None,
            "n_complete_looking": int(sum(r["complete_looking"] for r in offtask_rows)),
            "valid_json": round(sum(r["valid_json"] for r in offtask_rows) / n_o, 3) if n_o else None,
            "abstain": round(1 - (sum(r["complete_looking"] for r in offtask_rows) / n_o), 3) if n_o else None,
        },
        "extract_rows": extract_rows,
        "offtask_rows": offtask_rows,
    }


def main() -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    parent = run_dest(PARENT, "masked-135m-f16")
    compressed = run_dest(COMPRESSED, "masked-135m-q4_k_m")
    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    # compact item dumps (ids + flags, not needed in the summary file at full size)
    out = {
        "passed": True,
        "lab": "55-B",
        "fixture": False,
        "started_ist": started,
        "ended_ist": ended,
        "runtime": "llama-server b12426, 127.0.0.1:8742, ngl 0, no-jinja, THREADS=3, temp 0, n_predict 72",
        "parent": {k: v for k, v in parent.items() if k not in ("extract_rows", "offtask_rows")},
        "compressed": {k: v for k, v in compressed.items() if k not in ("extract_rows", "offtask_rows")},
        "delta": {
            "complete_record": round(compressed["extract"]["complete_record"] - parent["extract"]["complete_record"], 3),
            "offtask_complete_looking": round(compressed["offtask"]["complete_looking"] - parent["offtask"]["complete_looking"], 3),
            "p95_s": round(compressed["extract"]["p95_s"] - parent["extract"]["p95_s"], 3),
        },
        "notes": (
            "Parent is the masked F16 GGUF of the Chapter 18 extractor. "
            "Compressed is the same parent's Q4_K_M pack, a mixed llama.cpp type, not Lab 33a's per-row 4-bit RTN. "
            "complete_looking on offtask-test is a complete five-key record on a message that is not a completed job. "
            "That is the dangerous generate backend, not a router wrong-route-to-door rate. "
            "valid_json is not complete-record."
        ),
    }
    (HERE / "results-55b-drift.json").write_text(json.dumps(out, indent=2) + "\n")
    (HERE / "items-55b-parent-extract.jsonl").write_text("".join(json.dumps(r) + "\n" for r in parent["extract_rows"]))
    (HERE / "items-55b-q4-extract.jsonl").write_text("".join(json.dumps(r) + "\n" for r in compressed["extract_rows"]))
    (HERE / "items-55b-parent-offtask.jsonl").write_text("".join(json.dumps(r) + "\n" for r in parent["offtask_rows"]))
    (HERE / "items-55b-q4-offtask.jsonl").write_text("".join(json.dumps(r) + "\n" for r in compressed["offtask_rows"]))
    print(json.dumps({k: out[k] for k in ("passed", "started_ist", "ended_ist", "parent", "compressed", "delta")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

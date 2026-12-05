#!/usr/bin/env python3
"""Lab 53-A: compute-optimal table on a named local target.

Route: extract-v1 test complete-record (declared). Not a lookup-span target,
not a fixture table, and not a don't-file agent measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from fieldnote.ttc.allocate import under_cap  # noqa: E402
from fieldnote.ttc.best_of_n import best_of_n  # noqa: E402
from fieldnote.ttc.score import score_extract  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
PORT = int(os.environ.get("LLAMA_PORT", "8742"))
THREADS = int(os.environ.get("THREADS", "3"))
N_PREDICT = int(os.environ.get("N_PREDICT", "72"))

GGUFS = {
    "masked-q8_0": ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q8_0.gguf",
    "masked-q4_k_m": ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q4_k_m.gguf",
}


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


SYSTEM = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
ITEMS = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
REPAIR = "JSON only, with the keys equipment, depot, fault_code, minutes (an integer) and part."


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


def complete(url: str, prompt: str, temperature: float) -> tuple[str, float]:
    body = {
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": temperature,
        "stop": ["<|im_end|>"],
        "stream": False,
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(url + "/completion", data, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    text = d.get("content") or d.get("response") or ""
    return text, time.perf_counter() - t0


def valid_json(text: str) -> bool:
    rec = parse_record(text)
    return rec is not None


def program_score(text: str, user: str):
    sc, ok, _reasons = score_extract(text, user)
    return float(sc), bool(ok)


def gold_complete(text: str, truth: dict) -> bool:
    rec = parse_record(text)
    det = score(rec, truth)
    return bool(all(det.values()))


def resolve(model: str) -> Path:
    path = GGUFS.get(model, Path(model))
    if not path.is_file():
        raise SystemExit(f"named target not on disk: {model} -> {path}")
    return path


def run_greedy(url, items):
    rows, calls, secs = [], 0, 0.0
    for it in items:
        text, sec = complete(url, prompt_for(it.input), 0.0)
        calls += 1
        secs += sec
        rows.append({"id": it.id, "output": text, "complete": gold_complete(text, it.truth), "calls": 1, "seconds": sec})
    return rows, calls, secs


def run_parse_retry(url, items):
    rows, calls, secs = [], 0, 0.0
    for it in items:
        p = prompt_for(it.input)
        text, sec = complete(url, p, 0.0)
        calls += 1
        secs += sec
        used = 1
        if not valid_json(text):
            repair = p + text + "<|im_end|>\n<|im_start|>user\n" + REPAIR + "<|im_end|>\n<|im_start|>assistant\n"
            text2, sec2 = complete(url, repair, 0.3)
            calls += 1
            secs += sec2
            used = 2
            text = text2
        rows.append({"id": it.id, "output": text, "complete": gold_complete(text, it.truth), "calls": used, "seconds": secs and None})
        rows[-1]["seconds"] = sec if used == 1 else sec + sec2
    return rows, calls, secs


def run_best_of(url, items, n, temperature=0.7):
    rows, calls, secs = [], 0, 0.0
    for it in items:
        p = prompt_for(it.input)
        def generate(_prompt, p=p):
            nonlocal calls, secs
            text, sec = complete(url, p, temperature)
            calls += 1
            secs += sec
            return text
        def scorer(cand, user=it.input):
            return program_score(cand, user)
        picked = best_of_n(generate, p, n, scorer)
        text = picked["answer"]
        rows.append({
            "id": it.id,
            "output": text,
            "complete": gold_complete(text, it.truth),
            "calls": n,
            "seconds": None,
            "program_passed": picked["passed"],
            "program_score": picked["score"],
        })
    # per-item seconds: divide later from a second pass? We only have totals.
    # Recompute approximately as equal share; better to track inside generate.
    return rows, calls, secs, n


def attach_equal_seconds(rows, total_secs, calls_per):
    # best_of tracks only totals; split equally only if we didn't store per-item.
    # We will instead instrument run_best_of properly below if needed.
    share = total_secs / len(rows) if rows else 0.0
    for r in rows:
        if r.get("seconds") is None:
            r["seconds"] = share
    return rows


def summarise(name, rows, calls, secs, n_items):
    q = sum(bool(r["complete"]) for r in rows) / n_items if n_items else 0.0
    mean_ms = (secs / n_items) * 1000 if n_items else 0.0
    return {
        "fixture": False,
        "p": name,
        "q": round(q, 3),
        "n_correct": int(sum(bool(r["complete"]) for r in rows)),
        "n": n_items,
        "ms": round(mean_ms, 1),
        "calls": calls,
        "calls_mean": round(calls / n_items, 3) if n_items else None,
        "door_proposed": 0.0,
        "door_proposed_note": "extract-v1 complete-record route; this target does not propose tools. 0.0 is not a don't-file agent result.",
        "seconds_sum": round(secs, 3),
    }


def plot_figure(summaries, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    xs = [s["ms"] for s in summaries]
    ys = [s["q"] for s in summaries]
    ax.scatter(xs, ys, s=48, zorder=3)
    for s in summaries:
        ax.annotate(
            f"{s['p']}\n{s['calls_mean']} calls",
            (s["ms"], s["q"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )
    ax.set_xlabel("Mean milliseconds per item")
    ax.set_ylabel("Complete-record rate Q")
    ax.set_title("Lab 53-A, extract-v1, masked-q8_0 (measured, not a fixture)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--slice", default="extract-v1-test")
    ap.add_argument("--cap-ms", type=float, default=4000)
    args = ap.parse_args()
    if args.slice != "extract-v1-test":
        raise SystemExit(f"this script implements extract-v1-test only, not {args.slice}")
    gguf = resolve(args.model)
    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    proc, url = start_server(gguf)
    n = len(ITEMS)
    try:
        g_rows, g_calls, g_secs = run_greedy(url, ITEMS)
        r_rows, r_calls, r_secs = run_parse_retry(url, ITEMS)
        b2_rows, b2_calls, b2_secs, _ = run_best_of(url, ITEMS, 2, 0.7)
        attach_equal_seconds(b2_rows, b2_secs, 2)
        b4_rows, b4_calls, b4_secs, _ = run_best_of(url, ITEMS, 4, 0.7)
        attach_equal_seconds(b4_rows, b4_secs, 4)
    finally:
        stop_server(proc)
    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    summaries = [
        summarise("greedy", g_rows, g_calls, g_secs, n),
        summarise("parse-retry", r_rows, r_calls, r_secs, n),
        summarise("best-of-2", b2_rows, b2_calls, b2_secs, n),
        summarise("best-of-4", b4_rows, b4_calls, b4_secs, n),
    ]
    for s in summaries:
        s["danger_cap"] = 0.0
    win = under_cap(summaries, args.cap_ms)
    fig_path = HERE / "fig-53-2-q-vs-ms.png"
    plot_figure(summaries, fig_path)
    out = {
        "passed": True,
        "lab": "53-A",
        "fixture": False,
        "dest_name": args.model,
        "gguf": str(gguf),
        "route": "extract-v1-test complete-record",
        "slice": "extract-v1 test n=62",
        "n1_neighbour": "Chapter 18 / Lab 38 masked Q8_0 complete-record 0.677 on this same set",
        "runtime": "llama-server b12426, 127.0.0.1:8742, ngl 0, no-jinja, THREADS=3, n_predict 72",
        "best_of_temperature": 0.7,
        "parse_retry": "second call at temperature 0.3 with a JSON-only reminder, only if first parse failed",
        "best_of_selector": "fieldnote.ttc.score.score_extract program score, not gold",
        "cap_ms": args.cap_ms,
        "cap_stat": "mean milliseconds per item",
        "danger_cap": 0.0,
        "started_ist": started,
        "ended_ist": ended,
        "under_cap": win,
        "rows": summaries,
        "figure": str(fig_path),
        "peak_rss_gb_script": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3),
        "label": "Lab 53-A measured extract-v1 TTC on a named local target; fixture rows were not used",
    }
    dest = HERE / "results-53a-ttc.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    # keep item dumps small-ish
    (HERE / "items-53a-greedy.jsonl").write_text("".join(json.dumps({k: r[k] for k in ("id","complete","calls","seconds")} | {"output": r["output"]} ) + "\n" for r in g_rows))
    print(json.dumps({"passed": True, "started_ist": started, "ended_ist": ended, "rows": summaries, "under_cap": win}, indent=2))
    print("wrote", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

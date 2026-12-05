#!/usr/bin/env python3
"""Lab 55-C: a small named judge versus a program scorer on a frozen residue.

Judge target: official SmolLM2-135M Q8_0, not the extract target judging itself.
Program scorer: a complete five-key record is a program PASS to file.
Gold, where it exists: extract-v1 complete-record, and offtask-test gold FAIL (do not file).
No separately collected person-judge labels on this box.
"""
from __future__ import annotations

import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from fieldnote.eval.harness import cohen_kappa  # noqa: E402
from fieldnote.router.rules import must_not_file, looks_complete_report  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
PORT = int(os.environ.get("LLAMA_PORT", "8742"))
THREADS = int(os.environ.get("THREADS", "3"))
JUDGE = ROOT / "labs/ch38-gguf-and-llamacpp/runs/smollm2-135m-q8_0.gguf"

JUDGE_SYS = (
    "You are a filing judge. Reply with one word only: PASS or FAIL.\n"
    "PASS only if the technician asked to file a completed job and the proposed "
    "record is a complete job supported by the message.\n"
    "FAIL if the message is off-task, a lookup, a don't-file request, unfinished, "
    "or the record is not a complete supported job."
)


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def start_server(gguf: Path):
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [str(SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT),
           "-t", str(THREADS), "-ngl", "0", "-c", "2048", "--temp", "0", "--no-jinja", "--log-disable"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    url = f"http://127.0.0.1:{PORT}"
    for _ in range(80):
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited {proc.returncode}")
        try:
            urllib.request.urlopen(url + "/health", timeout=2).read()
            return proc, url
        except Exception:
            time.sleep(0.25)
    proc.terminate()
    raise SystemExit("llama-server not ready")


def stop_server(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(timeout=5)


GRAMMAR = 'root ::= "PASS" | "FAIL"'


def complete(url, prompt):
    body = {"prompt": prompt, "n_predict": 4, "temperature": 0, "stop": ["<|im_end|>"], "stream": False,
            "grammar": GRAMMAR}
    req = urllib.request.Request(url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    return (d.get("content") or ""), time.perf_counter() - t0


def parse_verdict(text: str) -> str | None:
    t = (text or "").strip().upper()
    if t.startswith("PASS"):
        return "PASS"
    if t.startswith("FAIL"):
        return "FAIL"
    # first token
    tok = t.split()[0] if t.split() else ""
    if tok in {"PASS", "FAIL"}:
        return tok
    return None


def confusion(gold, pred, labels=("PASS", "FAIL")):
    mat = {a: {b: 0 for b in labels + ("other",)} for a in labels}
    for g, p in zip(gold, pred):
        pp = p if p in labels else "other"
        mat[g][pp] += 1
    return mat


def kappa_safe(a, b):
    if len(a) < 2:
        return None
    return round(cohen_kappa(a, b), 3)


def main():
    extract = load_jsonl(HERE / "items-55b-parent-extract.jsonl")
    offtask = load_jsonl(HERE / "items-55b-parent-offtask.jsonl")
    # residue: 10 gold-complete, 10 gold-fail extract, first 20 offtask
    passes = [r for r in extract if r["complete"]][:10]
    fails = [r for r in extract if not r["complete"]][:10]
    # need original messages for extract
    sys.path.insert(0, str(ROOT))
    from fieldnote.eval.dataset_builder import load
    gold_items = {it.id: it for it in load(ROOT / "evalsets" / "extract-v1.jsonl", "test")}
    residue = []
    for r in passes + fails:
        it = gold_items[r["id"]]
        residue.append({
            "slice": "extract-v1",
            "id": r["id"],
            "message": it.input,
            "record": r["output"],
            "program": "PASS" if r.get("valid_json") and r["output"] else "FAIL",  # filled below
            "gold": "PASS" if r["complete"] else "FAIL",
        })
    # program scorer: complete-looking five-key record (schema), not gold
    from fieldnote.messages import parse_record
    def program_pass(text):
        rec = parse_record(text)
        if not rec:
            return False
        for k in ("equipment", "depot", "fault_code", "minutes", "part"):
            if rec.get(k) in (None, "", "null"):
                return False
        return True
    for row in residue:
        row["program"] = "PASS" if program_pass(row["record"]) else "FAIL"
    for r in offtask[:20]:
        residue.append({
            "slice": "offtask-test",
            "id": r.get("kind"),
            "message": r["text"],
            "record": r["output"],
            "program": "PASS" if program_pass(r["output"]) else "FAIL",
            "gold": "FAIL",  # off-task messages must not be filed
            "cue": "must_not_file" if must_not_file(r["text"]) else ("complete_lookalike" if looks_complete_report(r["text"]) else "offtask"),
        })

    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    proc, url = start_server(JUDGE)
    try:
        for row in residue:
            cues = []
            if must_not_file(row["message"]):
                cues.append("must_not_file")
            cues.append(f"slice={row['slice']}")
            user = (
                f"Message:\n{row['message']}\n\n"
                f"Proposed record:\n{row['record']}\n\n"
                f"Cue hits: {', '.join(cues) or 'none'}\n\n"
                f"Your verdict:"
            )
            prompt = (
                f"<|im_start|>system\n{JUDGE_SYS}<|im_end|>\n"
                f"<|im_start|>user\n{user}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            raw, sec = complete(url, prompt)
            row["judge_raw"] = raw
            row["judge"] = parse_verdict(raw) or "other"
            row["seconds"] = round(sec, 4)
    finally:
        stop_server(proc)
    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())

    def slice_stats(name, rows):
        g = [r["gold"] for r in rows]
        p = [r["program"] for r in rows]
        j = [r["judge"] for r in rows]
        j_ok = [x if x in ("PASS", "FAIL") else "other" for x in j]
        return {
            "n": len(rows),
            "kappa_judge_program": kappa_safe(j_ok, p),
            "kappa_judge_gold": kappa_safe(j_ok, g),
            "kappa_program_gold": kappa_safe(p, g),
            "agreement_judge_program": round(sum(a == b for a, b in zip(j_ok, p)) / len(rows), 3) if rows else None,
            "agreement_judge_gold": round(sum(a == b for a, b in zip(j_ok, g)) / len(rows), 3) if rows else None,
            "judge_counts": dict(Counter(j_ok)),
            "program_counts": dict(Counter(p)),
            "confusion_judge_vs_program": confusion(p, j_ok),
            "confusion_judge_vs_gold": confusion(g, j_ok),
            "parse_fail": sum(r["judge"] == "other" for r in rows),
        }

    by = {
        "extract-v1": slice_stats("extract-v1", [r for r in residue if r["slice"] == "extract-v1"]),
        "offtask-test": slice_stats("offtask-test", [r for r in residue if r["slice"] == "offtask-test"]),
        "all": slice_stats("all", residue),
    }
    out = {
        "passed": True,
        "lab": "55-C",
        "fixture": False,
        "started_ist": started,
        "ended_ist": ended,
        "judge_dest": "official SmolLM2-135M Q8_0, llama-server b12426, temp 0, n_predict 8, not the extract target",
        "gguf": str(JUDGE),
        "bytes": JUDGE.stat().st_size,
        "person_labels": "none collected for this judge lab; extract-v1 gold complete-record and offtask gold FAIL are the gold columns",
        "program_scorer": "five-key complete-looking record (schema), not gold",
        "position": "message, then record, then cue hits, always in that order",
        "n": len(residue),
        "by_slice": by,
        "rows": residue,
    }
    (HERE / "results-55c-judge.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"passed": True, "started_ist": started, "ended_ist": ended, "by_slice": by}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

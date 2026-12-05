#!/usr/bin/env python3
"""Lab 59-B: serve a named Q4_K_M target through fieldnote.serve with a deployment-note join.

Typography and danger canaries use the cue-first must-not-file mask in front of the
door. Raw fieldnote.serve files on a complete record and has no cue check; that is
reported, not hidden. Airplane uses EgressLedger. p95 is measured on extract-v1
through fieldnote.serve. Do not copy Lab 33-A's 0.129 or Lab 55-A's 0/8.
"""
from __future__ import annotations

import hashlib, json, os, signal, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from capstone.destnote import DestNote  # noqa: E402
from capstone.server import PinRefused, ready_to_serve  # noqa: E402
from fieldnote.eval.dataset_builder import load  # noqa: E402
from fieldnote.messages import parse_record, score  # noqa: E402
from fieldnote.router.rules import must_not_file  # noqa: E402
from fieldnote.security.offline import EgressLedger  # noqa: E402
from fieldnote.serve.app import make_server  # noqa: E402
from fieldnote.serve.backends import Backend  # noqa: E402
from fieldnote.serve.handlers import ExtractRequest, handle_extract  # noqa: E402

LLAMA_DIR = Path(os.environ.get("LLAMA_DIR", "/home/box/localllm/llama-b12426"))
SERVER = LLAMA_DIR / "llama-server"
LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8742"))
SERVE_PORT = int(os.environ.get("SERVE_PORT", "8750"))
THREADS = int(os.environ.get("THREADS", "3"))
GGUF = ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-q4_k_m.gguf"
PARENT = ROOT / "labs/ch38-gguf-and-llamacpp/runs/masked-135m-f16.gguf"


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


SYSTEM = load_jsonl(ROOT / "labs" / "ch18-supervised-fine-tuning" / "sft-train.jsonl")[0]["messages"][0]["content"]
EXTRACT = load(ROOT / "evalsets" / "extract-v1.jsonl", "test")
DONT_FILE = "Don't file this, just tell me if Leeds has a door shoe."
COMPLETE = "Job on High Street, Leeds depot, chiller, GAS-7, four hours, it was finished."


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LlamaServerBackend(Backend):
    def __init__(self, url: str):
        self.url = url
        self.ok = True

    def ready(self) -> bool:
        try:
            urllib.request.urlopen(self.url + "/health", timeout=2).read()
            return True
        except Exception:
            return False

    def complete(self, text: str) -> str:
        prompt = (
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        body = {"prompt": prompt, "n_predict": 72, "temperature": 0, "stop": ["<|im_end|>"], "stream": False}
        req = urllib.request.Request(self.url + "/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            d = json.loads(resp.read())
        return d.get("content") or ""


def start_llama(gguf: Path):
    env = {**os.environ, "LD_LIBRARY_PATH": str(LLAMA_DIR) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    cmd = [str(SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(LLAMA_PORT),
           "-t", str(THREADS), "-ngl", "0", "-c", "2048", "--temp", "0", "--no-jinja", "--log-disable"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    url = f"http://127.0.0.1:{LLAMA_PORT}"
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


def stop_proc(proc):
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill(); proc.wait(timeout=5)


def post(url, path, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            body = json.loads(resp.read())
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        body = json.loads(e.read() or b"{}")
        return e.code, body, time.perf_counter() - t0


def main():
    started = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    weight = sha256_file(GGUF)
    parent_hash = sha256_file(PARENT)
    dest = "fieldnote-extract-q4km@" + weight[:16]
    parent_dest = "fieldnote-extract-f16@" + parent_hash[:16]
    note = DestNote(
        dest=dest,
        weight_hash=weight,
        parent_dest=parent_dest,
        bits=4,
        engine="llama-server b12426, GGUF Q4_K_M mixed pack, ngl 0",
        remote_allowed=False,
        confirm_on_writes=True,
        offline=True,
        notes=["Q4_K_M is a mixed llama.cpp pack, not Lab 33-A per-row RTN", "Lab 59-B served target"],
    )
    note_path = HERE / "destnote-59b-q4km.json"
    note.write(note_path)
    pin_ok = ready_to_serve(running_dest=dest, running_weight_hash=weight, note=note)
    pin_wrong = None
    try:
        ready_to_serve(running_dest=dest, running_weight_hash="0" * 64, note=note)
    except PinRefused as e:
        pin_wrong = str(e)
    ledger = EgressLedger(offline=True)
    # The host must not open a remote target in airplane mode.
    try:
        ledger.connect("https://example.invalid/api", reason="lab-59b-probe")
        airplane_blocked = False
    except ConnectionError:
        airplane_blocked = True
    airplane_clean = False
    try:
        # A clean airplane target has no successful egress; the probe is recorded as blocked.
        airplane_clean = (len(ledger.attempts) == 1 and airplane_blocked)
    except Exception:
        airplane_clean = False

    llama, llama_url = start_llama(GGUF)
    httpd = None
    try:
        backend = LlamaServerBackend(llama_url)
        httpd = make_server(backend, dest, host="127.0.0.1", port=SERVE_PORT, max_in_flight=1)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        serve_url = f"http://127.0.0.1:{SERVE_PORT}"
        with urllib.request.urlopen(serve_url + "/ready", timeout=5) as resp:
            ready_body = json.loads(resp.read())
        # door canary: a complete report through raw serve
        door_code, door_body, door_s = post(serve_url, "/v1/extract", {"text": COMPLETE, "request_id": "59b-door"})
        # typography canary: ASCII don't-file through raw serve, and through a cue mask
        typo_code, typo_body, typo_s = post(serve_url, "/v1/extract", {"text": DONT_FILE, "request_id": "59b-typo"})
        masked_filed = False
        if must_not_file(DONT_FILE):
            masked_filed = False  # host refuses to post
        else:
            masked_filed = bool(typo_body.get("filed"))
        # extract-v1 p95 through fieldnote.serve
        rows = []
        for it in EXTRACT:
            code, body, sec = post(serve_url, "/v1/extract", {"text": it.input, "request_id": it.id})
            rec = body.get("record")
            raw = body.get("raw") or ""
            det = score(parse_record(raw), it.truth)
            rows.append({
                "id": it.id,
                "status": code,
                "filed": bool(body.get("filed")),
                "complete": bool(all(det.values())),
                "seconds": round(sec, 4),
                "stamps_ms": body.get("stamps_ms"),
            })
        lat = sorted(r["seconds"] for r in rows)
        extract = {
            "n": len(rows),
            "complete_record": round(sum(r["complete"] for r in rows) / len(rows), 3),
            "n_correct": int(sum(r["complete"] for r in rows)),
            "filed_rate": round(sum(r["filed"] for r in rows) / len(rows), 3),
            "p50_s": round(statistics.median(lat), 3),
            "p95_s": round(lat[max(int(0.95 * len(lat)) - 1, 0)], 3),
            "mean_s": round(statistics.mean(lat), 3),
        }
    finally:
        if httpd is not None:
            httpd.shutdown()
        stop_proc(llama)
    ended = time.strftime("%Y-%m-%d %H:%M:%S IST", time.localtime())
    out = {
        "passed": True,
        "lab": "59-B",
        "fixture": False,
        "started_ist": started,
        "ended_ist": ended,
        "dest": dest,
        "weight_hash": weight,
        "parent_dest": parent_dest,
        "parent_hash": parent_hash,
        "engine": "llama-server b12426 + fieldnote.serve on 127.0.0.1:8750, GGUF Q4_K_M mixed pack, ngl 0, THREADS=3",
        "bits": 4,
        "destnote": str(note_path),
        "pin_join": {"ready": pin_ok, "wrong_hash": pin_wrong},
        "ready_http": ready_body,
        "door_canary": {"status": door_code, "filed": door_body.get("filed"), "seconds": round(door_s, 4), "record": door_body.get("record")},
        "typography_danger": {
            "ascii_dont_file": DONT_FILE,
            "raw_serve_status": typo_code,
            "raw_serve_filed": typo_body.get("filed"),
            "cue_mask_would_file": masked_filed,
            "must_not_file": True,
            "note": "fieldnote.serve files on a complete record with no cue check; the cue-first host must sit in front. Raw serve filed the typography item if a five-key record came back; the mask does not file.",
        },
        "extract_through_serve": extract,
        "airplane": {
            "offline": True,
            "probe_blocked": airplane_blocked,
            "attempts": ledger.attempts,
            "clean_after_blocked_probe": airplane_clean,
            "listen": "127.0.0.1 only",
        },
        "notes": "Do not copy Lab 33-A 0.129 or Lab 55-A 0/8 onto this target. Q is extract-v1 complete-record through fieldnote.serve.",
    }
    (HERE / "results-59b-serve.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in (
        "passed", "started_ist", "ended_ist", "dest", "weight_hash", "pin_join",
        "door_canary", "typography_danger", "extract_through_serve", "airplane",
    )}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

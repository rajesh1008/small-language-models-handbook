#!/usr/bin/env python3
"""Lab 43-C: replay, concurrency cap, and drain on the fake door. Not a target timing."""
from __future__ import annotations

import json, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.serve.app import make_server
from fieldnote.serve.backends import FakeBackend, valid_example


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


class SlowFile(FakeBackend):
    def __init__(self, delay, **kw):
        super().__init__(**kw)
        self.delay = delay
        self.started = threading.Event()

    def complete(self, text: str) -> str:
        self.started.set()
        time.sleep(self.delay)
        return super().complete(text)


def main():
    backend = FakeBackend({"door shoe": valid_example(), "broken": "not json"})
    httpd = make_server(backend, "fake:lab43c", "127.0.0.1", 0, max_in_flight=1)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        ok1, body1, _ = post(base + "/v1/extract", {"text": "Leeds lift, door shoe worn", "request_id": "r1"})
        ok2, body2, _ = post(base + "/v1/extract", {"text": "this should be ignored", "request_id": "r1"})
        replay_ok = (ok1 == 200 and body1["filed"] is True and ok2 == 200 and body2.get("replayed") is True
                     and body2["record"] == body1["record"] and httpd.state["tickets"] == 1)

        bad1, b1, _ = post(base + "/v1/extract", {"text": "this is broken", "request_id": "r2"})
        bad2, b2, _ = post(base + "/v1/extract", {"text": "this is broken", "request_id": "r2"})
        replay_422 = (bad1 == 422 and b1["filed"] is False and bad2 == 422 and b2.get("replayed") is True
                      and b2["filed"] is False)

        # Concurrency cap: one slow ticket holds the only slot; a second is 503.
        slow = SlowFile(0.6, replies={"door shoe": valid_example()})
        httpd2 = make_server(slow, "fake:lab43c-cap", "127.0.0.1", 0, max_in_flight=1)
        threading.Thread(target=httpd2.serve_forever, daemon=True).start()
        base2 = f"http://127.0.0.1:{httpd2.server_address[1]}"
        slow_result = {}

        def run_slow():
            slow_result["pair"] = post(base2 + "/v1/extract", {"text": "door shoe slow", "request_id": "slow"})

        th = threading.Thread(target=run_slow)
        th.start()
        slow.started.wait(timeout=2)
        cap_code, cap_body, cap_headers = post(base2 + "/v1/extract", {"text": "door shoe other", "request_id": "other"})
        th.join(timeout=5)
        httpd2.shutdown()
        cap_ok = cap_code == 503 and cap_body.get("error") == "at concurrency cap" and "Retry-After" in cap_headers

        # Drain: new tickets 503; health stays 200.
        drain_code, drain_body, _ = post(base + "/drain", {})
        ready_code, ready = get(base + "/ready")
        health_code, health = get(base + "/health")
        after, after_body, _ = post(base + "/v1/extract", {"text": "door shoe after drain", "request_id": "r3"})
        drain_ok = (drain_code == 200 and ready_code == 503 and ready["ready"] is False and ready["accepting"] is False
                    and health_code == 200 and health["status"] == "ok" and after == 503 and after_body.get("error") == "draining")

        out = {
            "replay_filed": replay_ok,
            "replay_422": replay_422,
            "cap_ok": cap_ok,
            "drain_ok": drain_ok,
            "cap_status": cap_code,
            "tickets_after_replay": httpd.state["tickets"],
            "passed": replay_ok and replay_422 and cap_ok and drain_ok,
            "label": "Lab 43-C canary: replay, cap, drain on a fake backend, not a target timing",
        }
    finally:
        httpd.shutdown()
    Path(__file__).with_name("results-43c.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

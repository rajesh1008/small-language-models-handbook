#!/usr/bin/env python3
"""Lab 43-A: the service files a valid fake reply and refuses an invalid one.

Uses FakeBackend, not a language model. Arithmetic of HTTP behaviour, not a target timing.
"""
from __future__ import annotations

import json, sys, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fieldnote.serve.app import make_server
from fieldnote.serve.backends import FakeBackend, valid_example


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def main():
    dest = "fake:lab43a"
    backend = FakeBackend({
        "door shoe": valid_example(),
        "broken": "I think it might be the motor, maybe 40 minutes?",
    })
    httpd = make_server(backend, dest, "127.0.0.1", 0)
    t = __import__("threading").Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        h = json.loads(urllib.request.urlopen(base + "/health", timeout=5).read())
        assert h["status"] == "ok" and h["dest"] == dest
        ok_code, ok = post(base + "/v1/extract", {"text": "Leeds lift, door shoe worn", "request_id": "t1"})
        bad_code, bad = post(base + "/v1/extract", {"text": "this is broken JSON", "request_id": "t2"})
        out = {
            "health_dest": h["dest"],
            "valid_status": ok_code,
            "valid_filed": ok.get("filed"),
            "valid_record": ok.get("record"),
            "invalid_status": bad_code,
            "invalid_filed": bad.get("filed"),
            "invalid_error": bad.get("error"),
            "state": {k: httpd.state[k] for k in ("tickets", "filed")},
            "passed": ok_code == 200 and ok.get("filed") is True and bad_code == 422 and bad.get("filed") is False,
            "label": "Lab 43-A canary: fake backend, not a model target",
        }
    finally:
        httpd.shutdown()
    Path(__file__).with_name("results-43a.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

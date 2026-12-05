#!/usr/bin/env python3
"""Lab 47-A: the UI session and door client honour 200/422 and reset, without Streamlit or a model."""
from __future__ import annotations
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.ui.door_client import DoorClient, DoorError
from fieldnote.ui.session import Session, Ticket
from fieldnote.serve.handlers import ExtractRequest, handle_extract
from fieldnote.serve.backends import FakeBackend  # may not exist - fallback below


def make_backend():
    try:
        from fieldnote.serve.backends import FakeDoorBackend
        return FakeDoorBackend()
    except ImportError:
        pass
    try:
        from fieldnote.serve.backends import FixtureBackend
        return FixtureBackend()
    except ImportError:
        pass

    class Tiny:
        def complete(self, text: str) -> str:
            # A complete record only when the text contains the Leeds fixture cue.
            if "Leeds lift" in text or "door shoe worn" in text:
                return '{"equipment":"lift","depot":"Leeds","fault_code":"DOOR","minutes":12,"part":"shoe"}'
            return "The door is stuck, I will look into it."
    return Tiny()


def start_door(backend, dest="lab47-fake"):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def _send(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "dest": dest})
            if self.path == "/ready":
                return self._send(200, {"ready": True, "dest": dest})
            return self._send(404, {"error": "no"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(n).decode() or "{}")
            if self.path != "/v1/extract":
                return self._send(404, {"error": "no"})
            text = payload.get("text") or ""
            if not text.strip():
                return self._send(400, {"error": "empty text", "filed": False})
            resp = handle_extract(ExtractRequest(text, payload.get("request_id") or ""), backend, dest)
            body = {
                "ok": resp.ok, "filed": resp.filed, "record": resp.record, "raw": resp.raw,
                "error": resp.error, "dest": resp.dest, "request_id": resp.request_id,
                "stamps_ms": resp.stamps_ms,
            }
            return self._send(resp.status, body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def main():
    # Session, no HTTP.
    s = Session()
    a = s.add(Ticket("aaaaaaaa", "job A", 200, True, "d", {"minutes": 12}, None))
    b = s.add(Ticket("bbbbbbbb", "job B", 422, False, "d", None, "incomplete"))
    assert s.filed_count == 1 and s.last is b
    s.reset_tickets()
    assert s.tickets == [] and s.settings.door_url.endswith("8080")
    s.settings.clerk_name = "Priya"
    s.reset_all()
    assert s.settings.clerk_name == ""

    backend = make_backend()
    httpd = start_door(backend)
    host, port = httpd.server_address
    client = DoorClient(f"http://{host}:{port}", timeout=5)
    h, hb = client.health()
    r, rb = client.ready()
    assert h == 200 and r == 200 and hb.get("dest") == "lab47-fake"
    ok = client.extract("Leeds lift, door shoe worn", request_id="t1")
    bad = client.extract("this is a fluent sentence", request_id="t2")
    empty = client.extract("   ", request_id="t3")
    assert ok.status == 200 and ok.filed is True and ok.body["record"]["depot"] == "Leeds"
    assert bad.status == 422 and bad.filed is False
    assert empty.status == 400 and empty.filed is False
    sess = Session()
    sess.add(Ticket(ok.request_id, "Leeds lift, door shoe worn", ok.status, ok.filed, ok.dest,
                    ok.body.get("record"), ok.body.get("error")))
    sess.add(Ticket(bad.request_id, "this is a fluent sentence", bad.status, bad.filed, bad.dest,
                    bad.body.get("record"), bad.body.get("error")))
    assert sess.filed_count == 1
    httpd.shutdown()
    out = {
        "passed": True,
        "health": h,
        "ready": r,
        "filed_status": ok.status,
        "not_filed_status": bad.status,
        "empty_status": empty.status,
        "filed_count": 1,
        "label": "in-process fake door, not a 135M target",
    }
    Path(__file__).with_name("results-47a.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

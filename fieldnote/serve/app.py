"""A single-model Fieldnote HTTP service (Chapter 43).

Built on the standard library so it runs without FastAPI. The same handlers can
sit behind a FastAPI skin later; see labs/ch43-serving-service/fastapi_skin.py.

The first draft filed only after the schema. This revision adds three contracts
the deployment note must name: an in-memory request_id replay cache (one process),
a concurrency cap with 503 Retry-After, and a drain that stops new tickets.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .handlers import ExtractRequest, handle_extract


def _json_body(res):
    return {
        "ok": res.ok,
        "filed": res.filed,
        "record": res.record,
        "raw": res.raw,
        "error": res.error,
        "dest": res.dest,
        "request_id": res.request_id,
        "stamps_ms": res.stamps_ms,
        "replayed": False,
    }


def make_handler(backend, dest: str, state: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: dict, extra_headers: dict | None = None):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                return self._send(200, {"status": "ok", "dest": dest})
            if path == "/ready":
                with state["lock"]:
                    accepting = state["accepting"]
                    in_flight = state["in_flight"]
                ready = bool(backend.ready()) and accepting
                return self._send(200 if ready else 503, {
                    "ready": ready, "dest": dest, "accepting": accepting, "in_flight": in_flight,
                })
            if path == "/metrics":
                with state["lock"]:
                    snap = {k: state[k] for k in ("in_flight", "tickets", "filed", "dest", "accepting")}
                    snap["replays"] = len(state["cache"])
                    snap["max_in_flight"] = state["max_in_flight"]
                return self._send(200, snap)
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/drain":
                with state["lock"]:
                    state["accepting"] = False
                    in_flight = state["in_flight"]
                return self._send(200, {"accepting": False, "in_flight": in_flight, "dest": dest})
            if path != "/v1/extract":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            if n > state["max_body"]:
                return self._send(400, {"error": "body too large", "filed": False, "dest": dest})
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "invalid JSON body", "filed": False, "dest": dest})
            text = payload.get("text") or ""
            if not str(text).strip():
                return self._send(400, {"error": "text is required", "filed": False, "dest": dest})
            req = ExtractRequest(text=str(text), request_id=str(payload.get("request_id") or ""),
                                 stream=bool(payload.get("stream")))

            with state["lock"]:
                if req.request_id and req.request_id in state["cache"]:
                    code, body = state["cache"][req.request_id]
                    body = dict(body)
                    body["replayed"] = True
                    return self._send(code, body)
                if not state["accepting"]:
                    return self._send(503, {"error": "draining", "filed": False, "dest": dest},
                                      {"Retry-After": "1"})
                cap = state["max_in_flight"]
                if cap is not None and state["in_flight"] >= cap:
                    return self._send(503, {"error": "at concurrency cap", "filed": False, "dest": dest,
                                            "in_flight": state["in_flight"], "max_in_flight": cap},
                                      {"Retry-After": "1"})
                state["in_flight"] += 1
            try:
                res = handle_extract(req, backend, dest)
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1
                    state["tickets"] += 1
                    if res.filed:
                        state["filed"] += 1
            body = _json_body(res)
            if req.request_id:
                with state["lock"]:
                    state["cache"][req.request_id] = (res.status, body)
            return self._send(res.status, body)

    return Handler


def make_server(backend, dest: str, host: str = "127.0.0.1", port: int = 0,
                max_in_flight: int | None = None, max_body: int = 65536):
    state = {
        "lock": threading.Lock(),
        "in_flight": 0,
        "tickets": 0,
        "filed": 0,
        "dest": dest,
        "accepting": True,
        "cache": {},
        "max_in_flight": max_in_flight,
        "max_body": max_body,
    }
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, dest, state))
    httpd.state = state
    return httpd


def serve_forever(backend, dest: str, host: str = "127.0.0.1", port: int = 8080,
                  max_in_flight: int | None = None):
    httpd = make_server(backend, dest, host, port, max_in_flight=max_in_flight)
    print(f"listening on http://{host}:{httpd.server_address[1]} target={dest}")
    httpd.serve_forever()

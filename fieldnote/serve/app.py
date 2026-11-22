"""A single-model Fieldnote HTTP service (Chapter 43).

Built on the standard library so it runs without FastAPI. The same handlers can
sit behind a FastAPI skin later; see labs/ch43-serving-service/fastapi_skin.py.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .handlers import ExtractRequest, handle_extract


def make_handler(backend, dest: str, state: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return  # tests and the book labs keep their own logs

        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                return self._send(200, {"status": "ok", "dest": dest})
            if path == "/ready":
                ready = bool(backend.ready())
                return self._send(200 if ready else 503, {"ready": ready, "dest": dest})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/v1/extract":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "invalid JSON body", "filed": False})
            text = payload.get("text") or ""
            if not str(text).strip():
                return self._send(400, {"error": "text is required", "filed": False})
            req = ExtractRequest(text=str(text), request_id=str(payload.get("request_id") or ""),
                                 stream=bool(payload.get("stream")))
            with state["lock"]:
                state["in_flight"] += 1
            try:
                res = handle_extract(req, backend, dest)
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1
                    state["tickets"] += 1
                    if res.filed:
                        state["filed"] += 1
            return self._send(res.status, {
                "ok": res.ok,
                "filed": res.filed,
                "record": res.record,
                "raw": res.raw,
                "error": res.error,
                "dest": res.dest,
                "request_id": res.request_id,
                "stamps_ms": res.stamps_ms,
            })

    return Handler


def make_server(backend, dest: str, host: str = "127.0.0.1", port: int = 0):
    state = {"lock": threading.Lock(), "in_flight": 0, "tickets": 0, "filed": 0, "dest": dest}
    httpd = ThreadingHTTPServer((host, port), make_handler(backend, dest, state))
    httpd.state = state
    return httpd


def serve_forever(backend, dest: str, host: str = "127.0.0.1", port: int = 8080):
    httpd = make_server(backend, dest, host, port)
    print(f"listening on http://{host}:{httpd.server_address[1]} dest={dest}")
    httpd.serve_forever()

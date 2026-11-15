"""Chapter 9: a fault-injecting HTTP proxy for testing clients. Forwards to a real model server,
but fails a chosen fraction of requests with 503, or stalls them, reproducibly (seeded).

    python fault_proxy.py --port 8099 --target http://localhost:8091 --fail 0.3 --stall 0.1
"""
import argparse
import http.server
import random
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8099)
ap.add_argument("--target", default="http://localhost:8091")
ap.add_argument("--fail", type=float, default=0.3, help="fraction answered with HTTP 503")
ap.add_argument("--stall", type=float, default=0.0, help="fraction that hang for 30 s before answering")
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
rng = random.Random(args.seed)


class Proxy(http.server.BaseHTTPRequestHandler):
    def _forward(self, body=None):
        roll = rng.random()
        if roll < args.fail:
            self.send_response(503)
            self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(b'{"error": "injected: server overloaded"}')
            return
        if roll < args.fail + args.stall:
            time.sleep(30)
        req = urllib.request.Request(args.target + self.path, data=body, method=self.command,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
            self.send_response(r.status)
            self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
            self.end_headers()
            self.wfile.write(data)

    def do_POST(self):
        try:
            self._forward(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        except (BrokenPipeError, ConnectionResetError):
            pass                     # the client gave up (its timeout fired) before we answered

    def do_GET(self):
        self._forward()

    def log_message(self, *a):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Proxy).serve_forever()

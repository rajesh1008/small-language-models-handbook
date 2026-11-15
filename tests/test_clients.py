"""Chapter 9: client-layer behaviour that must not regress. No model server needed."""
import http.server
import json
import threading

import pytest

from fieldnote.clients.gateway import Gateway, Provider
from fieldnote.clients.history import History


def test_history_keeps_system_pins_and_newest_turns():
    h = History("SYS", budget=60)
    h.pin("first job: filter bank")
    for i in range(20):
        h.add("user", f"job {i} " + "x" * 40)
        h.add("assistant", "Logged.")
    msgs = h.messages()
    assert msgs[0]["role"] == "system" and "filter bank" in msgs[0]["content"]
    assert msgs[-1]["content"] == "Logged."             # newest turn survives
    assert h.dropped > 0 and len(msgs) - 1 + h.dropped == 40


def _server(status, body=b'{"choices":[{"message":{"content":"ok"}}]}'):
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_gateway_falls_back_and_trips_breaker():
    bad, bad_url = _server(503)
    good, good_url = _server(200)
    gw = Gateway([Provider("bad", bad_url, "m", timeout=2, retries=0),
                  Provider("good", good_url, "m", timeout=2, retries=0)], trip_after=2, cool_off=60)
    providers = [gw.chat([{"role": "user", "content": "hi"}]).provider for _ in range(3)]
    assert providers == ["good"] * 3
    assert gw.providers[0].open_until > 0                # breaker opened after two failures
    bad.shutdown(), good.shutdown()


def test_gateway_does_not_retry_client_errors():
    srv, url = _server(400, b'{"error":"bad request"}')
    gw = Gateway([Provider("p", url, "m", timeout=2, retries=3)])
    with pytest.raises(RuntimeError) as e:
        gw.chat([{"role": "user", "content": "hi"}])
    assert str(e.value).count("HTTP 400") == 1          # one attempt, not four
    srv.shutdown()


def test_provider_params_are_sent():
    seen = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"ok"}}]}')

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    gw = Gateway([Provider("p", f"http://127.0.0.1:{srv.server_address[1]}/v1", "m",
                           params={"reasoning_effort": "none"})])
    gw.chat([{"role": "user", "content": "hi"}], temperature=0)
    assert seen["reasoning_effort"] == "none" and seen["temperature"] == 0
    srv.shutdown()

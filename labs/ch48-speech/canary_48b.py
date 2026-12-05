#!/usr/bin/env python3
"""Lab 48-B: voice pipeline files only on 200, and never speaks a 422 as filed.

Uses a fake transcriber, a fake speaker, and the Lab 47 in-process door. No Whisper.
"""
from __future__ import annotations
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.serve.handlers import ExtractRequest, handle_extract
from fieldnote.ui.door_client import DoorClient
from fieldnote.voice.audio import sine
from fieldnote.voice.budget import FIXTURE_STAGES, total_ms
from fieldnote.voice.pipeline import FakeSpeaker, FakeTranscriber, VoicePipeline


class Tiny:
    def complete(self, text: str) -> str:
        if "Leeds lift" in text or "door shoe worn" in text:
            return '{"equipment":"lift","depot":"Leeds","fault_code":"DOOR","minutes":12,"part":"shoe"}'
        return "The door is stuck, I will look into it."


def start_door(backend, dest="lab48-fake"):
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
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def main() -> dict:
    httpd = start_door(Tiny())
    client = DoorClient(f"http://127.0.0.1:{httpd.server_address[1]}", timeout=5.0)
    clip = sine(0.25)
    tts = FakeSpeaker()
    filed = VoicePipeline(client, FakeTranscriber("Leeds lift, door shoe worn"), tts).handle(clip, "r-leeds")
    assert filed.reply and filed.reply.status == 200 and filed.reply.filed
    assert filed.spoke_filed_line is True
    assert b"Filed" in filed.spoken and b"Leeds" in filed.spoken

    tts2 = FakeSpeaker()
    refused = VoicePipeline(client, FakeTranscriber("hello there, just chatting"), tts2).handle(clip, "r-chat")
    assert refused.reply and refused.reply.status == 422 and not refused.reply.filed
    assert refused.spoke_filed_line is False
    assert b"could not file" in refused.spoken.lower()
    assert b"Filed" not in refused.spoken

    tts3 = FakeSpeaker()
    empty = VoicePipeline(client, FakeTranscriber("  "), tts3).handle(clip, "r-empty")
    assert empty.reply is None and empty.spoke_filed_line is False
    assert b"did not catch" in empty.spoken.lower()

    httpd.shutdown()
    row = {
        "passed": True,
        "filed_status": filed.reply.status,
        "filed_spoken": filed.spoken.decode(),
        "refused_status": refused.reply.status,
        "refused_spoken": refused.spoken.decode(),
        "empty_posts": False,
        "fixture_budget_ms": total_ms(FIXTURE_STAGES),
        "label": "fake STT/TTS and fake door, not a Whisper target",
    }
    out = Path(__file__).with_name("results-48b.json")
    out.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2))
    return row


if __name__ == "__main__":
    main()

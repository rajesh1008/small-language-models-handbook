"""HTTP client for the Chapter 43 door. The UI does not file records itself."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass


class DoorError(RuntimeError):
    pass


@dataclass
class DoorReply:
    status: int
    body: dict
    filed: bool
    request_id: str

    @property
    def dest(self) -> str:
        return str(self.body.get("dest") or "")


class DoorClient:
    def __init__(self, base: str = "http://127.0.0.1:8080", timeout: float = 30.0):
        self.base = base.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str) -> tuple[int, dict]:
        try:
            with urllib.request.urlopen(self.base + path, timeout=self.timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode())
            except Exception:
                body = {"error": e.reason}
            return e.code, body
        except urllib.error.URLError as e:
            raise DoorError(f"door not reachable at {self.base}: {e.reason}") from e

    def _post(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            self.base + path,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read().decode())
            except Exception:
                body = {"error": e.reason}
            return e.code, body
        except urllib.error.URLError as e:
            raise DoorError(f"door not reachable at {self.base}: {e.reason}") from e

    def health(self) -> tuple[int, dict]:
        return self._get("/health")

    def ready(self) -> tuple[int, dict]:
        return self._get("/ready")

    def extract(self, text: str, request_id: str = "") -> DoorReply:
        status, body = self._post("/v1/extract", {"text": text, "request_id": request_id})
        filed = bool(body.get("filed")) if isinstance(body, dict) else False
        if status == 200:
            filed = True if "filed" not in body else bool(body.get("filed"))
        elif status in (422, 400, 503):
            filed = False
        rid = ""
        if isinstance(body, dict):
            rid = str(body.get("request_id") or request_id)
        return DoorReply(status, body if isinstance(body, dict) else {"raw": body}, filed, rid)

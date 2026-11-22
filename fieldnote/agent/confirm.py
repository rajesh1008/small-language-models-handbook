from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field


def canonical(args: dict) -> str:
    return json.dumps(args, sort_keys=True, separators=(",", ":"))


def _sha(s: bytes) -> str:
    return hashlib.sha256(s).hexdigest()


@dataclass
class TokenStore:
    ttl_seconds: float = 120.0
    _items: dict[str, dict] = field(default_factory=dict)

    def mint(self, session_id: str, name: str, args: dict) -> str:
        token = os.urandom(16).hex()
        h_args = _sha(f"{session_id}:{name}:{canonical(args)}".encode())
        self._items[_sha(token.encode())] = {
            "h": h_args,
            "expires": time.time() + self.ttl_seconds,
            "used": False,
        }
        return token

    def check(self, token: str, session_id: str, name: str, args: dict) -> str | None:
        rec = self._items.get(_sha(token.encode()))
        if rec is None:
            return "unknown_token"
        if rec["used"]:
            return "replay"
        if time.time() > rec["expires"]:
            return "expired"
        h_args = _sha(f"{session_id}:{name}:{canonical(args)}".encode())
        if h_args != rec["h"]:
            return "argument_mismatch"
        rec["used"] = True
        return None

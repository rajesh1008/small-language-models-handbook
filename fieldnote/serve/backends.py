"""Backends the Chapter 43 service can call. A fake one is for tests and Lab 43-A."""
from __future__ import annotations

import json
from dataclasses import dataclass


class Backend:
    def complete(self, text: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def ready(self) -> bool:
        return True


@dataclass
class FakeBackend(Backend):
    """Deterministic replies, keyed by a substring of the clerk's text. Used in Lab 43-A."""
    replies: dict[str, str]
    default: str = "{}"

    def complete(self, text: str) -> str:
        for needle, reply in self.replies.items():
            if needle in text:
                return reply
        return self.default


def valid_example() -> str:
    rec = {
        "equipment": "lift",
        "depot": "Leeds",
        "fault_code": "E104",
        "minutes": 45,
        "part": "door shoe",
    }
    return json.dumps(rec)

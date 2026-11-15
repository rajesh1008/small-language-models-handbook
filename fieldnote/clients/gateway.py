"""Fieldnote's model gateway (Chapter 9): one call, several OpenAI-compatible providers.

Tries providers in order with per-provider timeouts and retries, opens a circuit breaker on a
provider that keeps failing, and records which provider answered. Standard library only.
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Provider:
    name: str
    base: str                     # e.g. http://localhost:11434/v1
    model: str
    timeout: float = 20.0
    retries: int = 1
    api_key: str = "local"        # local servers ignore it; hosted ones read it from the environment
    failures: int = 0
    open_until: float = 0.0       # circuit breaker: skip this provider until this time
    params: dict = field(default_factory=dict)   # provider-specific body fields, e.g. reasoning_effort


@dataclass
class GatewayReply:
    text: str
    provider: str
    attempts: list = field(default_factory=list)
    seconds: float = 0.0


class Gateway:
    def __init__(self, providers: list[Provider], trip_after: int = 3, cool_off: float = 30.0):
        self.providers, self.trip_after, self.cool_off = providers, trip_after, cool_off

    def _call(self, p: Provider, messages, **params) -> str:
        body = {"model": p.model, "messages": messages, **params, **p.params}
        req = urllib.request.Request(p.base + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": f"Bearer {p.api_key}"})
        with urllib.request.urlopen(req, timeout=p.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def chat(self, messages, **params) -> GatewayReply:
        t0, attempts = time.perf_counter(), []
        for p in self.providers:
            if time.time() < p.open_until:
                attempts.append((p.name, "skipped: circuit open", 0.0))
                continue
            for k in range(p.retries + 1):
                ta = time.perf_counter()
                try:
                    text = self._call(p, messages, **params)
                    p.failures = 0
                    attempts.append((p.name, "ok", round(time.perf_counter() - ta, 2)))
                    return GatewayReply(text, p.name, attempts, time.perf_counter() - t0)
                except urllib.error.HTTPError as e:
                    attempts.append((p.name, f"HTTP {e.code}", round(time.perf_counter() - ta, 2)))
                    if e.code < 500 and e.code not in (408, 429):
                        break                       # our request is wrong; retrying will not help
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    attempts.append((p.name, type(e).__name__, round(time.perf_counter() - ta, 2)))
                if k < p.retries:
                    time.sleep(0.25 * 2 ** k * (0.5 + random.random()))
            p.failures += 1
            if p.failures >= self.trip_after:
                p.open_until = time.time() + self.cool_off
        raise RuntimeError(f"all providers failed: {attempts}")

"""Fieldnote's client for local models (Chapter 9).

Speaks Ollama's native chat API with only the standard library, so it runs on any machine with
Python. Adds what a production client needs: streaming, per-request options, explicit timeouts,
retries with exponential backoff and jitter, and timing for every request.
"""
from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

BASE = "http://localhost:11434"
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}


class ModelError(RuntimeError):
    """A request failed in a way the caller must handle (after any retries)."""


@dataclass
class Reply:
    text: str
    prompt_tokens: int
    output_tokens: int
    ttft_s: float | None          # time to first token (streaming only)
    total_s: float
    attempts: int = 1
    raw: dict = field(default_factory=dict, repr=False)


def _post(url: str, body: dict, timeout: float):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def chat(model: str, messages: list[dict], *, options: dict | None = None, think: bool | None = False,
         fmt: dict | str | None = None, stream: bool = False, on_token=None, base: str = BASE,
         timeout: float = 60.0, retries: int = 2, backoff: float = 0.5) -> Reply:
    """One chat turn. `timeout` bounds connecting and each read; `retries` re-sends only on
    connection errors, timeouts and retryable HTTP statuses, never on a 4xx caused by the request."""
    body = {"model": model, "messages": messages, "stream": stream, "options": options or {}}
    if think is not None:
        body["think"] = think
    if fmt is not None:
        body["format"] = fmt
    last = None
    for attempt in range(1, retries + 2):
        t0, ttft, parts = time.perf_counter(), None, []
        try:
            with _post(f"{base}/api/chat", body, timeout) as r:
                if not stream:
                    d = json.loads(r.read())
                    return Reply(d["message"]["content"], d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                                 None, time.perf_counter() - t0, attempt, d)
                for line in r:                      # newline-delimited JSON, one object per chunk
                    d = json.loads(line)
                    piece = d.get("message", {}).get("content", "")
                    if piece:
                        ttft = ttft if ttft is not None else time.perf_counter() - t0
                        parts.append(piece)
                        if on_token:
                            on_token(piece)
                    if d.get("done"):
                        return Reply("".join(parts), d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                                     ttft, time.perf_counter() - t0, attempt, d)
                raise ModelError("stream ended without a final chunk")
        except urllib.error.HTTPError as e:
            if e.code not in RETRYABLE_HTTP:
                raise ModelError(f"HTTP {e.code}: {e.read()[:200]!r}") from e
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
        if attempt <= retries:
            time.sleep(backoff * 2 ** (attempt - 1) * (0.5 + random.random()))   # jittered exponential backoff
    raise ModelError(f"{model} failed after {retries + 1} attempts: {last}")

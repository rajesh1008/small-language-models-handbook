"""Minimal client for a local Ollama server, standard library only (Chapter 2).

Ollama listens on http://localhost:11434 by default. If it is not running we
raise a clear error rather than hanging.
"""
import json
import urllib.error
import urllib.request

BASE = "http://localhost:11434"


class LocalModelUnavailable(RuntimeError):
    pass


def chat(model: str, messages: list[dict], base: str = BASE, timeout: float = 120.0,
         think: bool | None = False) -> str:
    """Send one chat request. `think=False` asks reasoning models to skip their
    hidden thinking, which can otherwise run for thousands of tokens (Chapter 2 lab)."""
    payload = {"model": model, "messages": messages, "stream": False}
    if think is not None:
        payload["think"] = think
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"{base}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"]
    except urllib.error.URLError as e:
        raise LocalModelUnavailable(f"no local model server at {base}: {e.reason}") from e
    except TimeoutError as e:
        raise LocalModelUnavailable(f"{model} did not answer within {timeout:.0f} s") from e


def list_models(base: str = BASE, timeout: float = 5.0) -> list[str]:
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=timeout) as r:
            return [m["name"] for m in json.loads(r.read())["models"]]
    except urllib.error.URLError as e:
        raise LocalModelUnavailable(f"no local model server at {base}: {e.reason}") from e


def chat_with_stats(model: str, prompt: str, base: str = BASE, timeout: float = 300.0,
                    think: bool | None = False) -> dict:
    """One request, plus the timings Ollama reports (all durations are in nanoseconds)."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "stream": False}
    if think is not None:
        payload["think"] = think
    req = urllib.request.Request(f"{base}/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except urllib.error.URLError as e:
        raise LocalModelUnavailable(f"no local model server at {base}: {e.reason}") from e
    except TimeoutError as e:
        raise LocalModelUnavailable(f"{model} did not answer within {timeout:.0f} s") from e
    ns = 1e9
    return {
        "answer": d["message"]["content"].strip(),
        "thinking_chars": len(d["message"].get("thinking") or ""),
        "prompt_tokens": d.get("prompt_eval_count", 0),
        "prefill_tps": d.get("prompt_eval_count", 0) / max(d.get("prompt_eval_duration", 1) / ns, 1e-9),
        "output_tokens": d.get("eval_count", 0),
        "decode_tps": d.get("eval_count", 0) / max(d.get("eval_duration", 1) / ns, 1e-9),
        "load_s": d.get("load_duration", 0) / ns,
        "total_s": d.get("total_duration", 0) / ns,
    }

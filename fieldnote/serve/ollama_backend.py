"""An Ollama backend for the Chapter 43 service. Not used by Lab 43-A."""
from __future__ import annotations

from fieldnote.clients.ollama_client import chat
from fieldnote.serve.backends import Backend


class OllamaBackend(Backend):
    def __init__(self, model: str, system: str, options: dict | None = None, base: str = "http://localhost:11434"):
        self.model = model
        self.system = system
        self.options = options or {"temperature": 0, "num_predict": 72}
        self.base = base

    def ready(self) -> bool:
        import json, urllib.request
        try:
            names = json.loads(urllib.request.urlopen(self.base + "/api/tags", timeout=2).read())
            return any(m.get("name") == self.model or m.get("name", "").startswith(self.model + ":")
                       for m in names.get("models", []))
        except Exception:
            return False

    def complete(self, text: str) -> str:
        r = chat(self.model, [{"role": "system", "content": self.system},
                              {"role": "user", "content": text}],
                 think=None, options=self.options, base=self.base, timeout=600)
        return r.text

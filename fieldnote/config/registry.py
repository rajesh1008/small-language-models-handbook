"""Fieldnote's model registry (Chapter 12): code asks for a role, the registry answers with a model.

Every entry can pin the Ollama digest of the exact model it was evaluated as. verify() compares the pins
with what the runtime is serving now, so a model that changed under the same name is caught before it
answers a single production request. A licence policy check runs at the same time.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT = Path(__file__).with_name("models.yaml")
ALLOWED_LICENCES = {"apache-2.0", "mit"}            # Harrow's policy; anything else needs a legal review


@dataclass
class ModelEntry:
    name: str
    family: str = ""
    licence: str = ""
    digest: str = ""                 # first 12 hex digits of the Ollama digest, when pinned
    think_control: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


class Registry:
    def __init__(self, path: Path = DEFAULT):
        raw = yaml.safe_load(Path(path).read_text())
        self.roles: dict[str, str] = raw["roles"]
        self.models: dict[str, ModelEntry] = {}
        for name, e in raw["models"].items():
            known = {k: e.pop(k) for k in ("family", "licence", "digest", "think_control", "options") if k in e}
            self.models[name] = ModelEntry(name=name, extra=e, **known)
        missing = [r for r, m in self.roles.items() if m not in self.models]
        if missing:
            raise ValueError(f"roles point at unregistered models: {missing}")

    def for_role(self, role: str) -> ModelEntry:
        return self.models[self.roles[role]]

    def request_kwargs(self, role: str) -> dict:
        """What a client needs for this role: model name, options and thinking control."""
        e = self.for_role(role)
        return {"model": e.name, "options": dict(e.options), **e.think_control}

    def verify(self, served: dict[str, str] | None = None, host: str = "http://localhost:11434") -> list[str]:
        """Return problems for every model a role uses. `served` maps name -> digest (for tests)."""
        if served is None:
            tags = json.loads(urllib.request.urlopen(f"{host}/api/tags", timeout=10).read())["models"]
            served = {m["name"].removesuffix(":latest"): m["digest"] for m in tags}
        problems = []
        for role, name in sorted(self.roles.items()):
            e = self.models[name]
            if name not in served:
                problems.append(f"{role}: {name} is not served by the runtime")
            elif e.digest and not served[name].startswith(e.digest):
                problems.append(f"{role}: {name} digest {served[name][:12]} != pinned {e.digest}; "
                                f"the model changed under the same name; rerun readiness and the bake-off")
            elif not e.digest:
                problems.append(f"{role}: {name} has no pinned digest")
            if e.licence not in ALLOWED_LICENCES:
                problems.append(f"{role}: {name} licence '{e.licence}' needs legal review")
        return problems

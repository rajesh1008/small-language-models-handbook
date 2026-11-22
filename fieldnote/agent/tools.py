from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

SideEffect = Literal["none", "read", "write", "irreversible"]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict
    side_effect: SideEffect
    run: Callable[[dict], dict]


class Catalogue:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate tool name")

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schema_miss(self, tool: Tool, args: dict) -> list[str]:
        schema = tool.schema or {}
        missing = []
        required = schema.get("required") or []
        props = schema.get("properties") or {}
        if not isinstance(args, dict):
            return ["args_not_object"]
        for key in required:
            if key not in args:
                missing.append(f"missing:{key}")
        if schema.get("additionalProperties") is False:
            for key in args:
                if key not in props:
                    missing.append(f"extra:{key}")
        for key, spec in props.items():
            if key not in args:
                continue
            val = args[key]
            typ = spec.get("type")
            if typ == "string" and not isinstance(val, str):
                missing.append(f"type:{key}")
            if typ == "integer" and not (isinstance(val, int) and not isinstance(val, bool)):
                missing.append(f"type:{key}")
            if typ == "integer" and isinstance(val, int) and not isinstance(val, bool):
                if "minimum" in spec and val < spec["minimum"]:
                    missing.append(f"min:{key}")
                if "maximum" in spec and val > spec["maximum"]:
                    missing.append(f"max:{key}")
        return missing

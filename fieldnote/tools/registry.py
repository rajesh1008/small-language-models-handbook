"""A type-safe tool registry for Fieldnote (Chapter 25).

Each tool declares a JSON Schema subset for its arguments: an object whose properties are string, integer,
number, boolean or enum, with a `required` list and no extra keys. The registry
  * renders tools in the OpenAI-compatible `tools` format, for prompts and for servers that accept it;
  * validates a parsed call (unknown tool, missing or extra argument, wrong type, value not in enum);
  * dispatches a validated call to its handler, and refuses anything that did not validate.
Nothing here trusts the model: every call is checked in code before it can have an effect.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict                       # {"type": "object", "properties": {...}, "required": [...]}
    handler: Callable[..., Any] | None = None
    side_effect: bool = False              # True: changes the world (book a visit), so it deserves a confirmation

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class Call:
    name: str
    arguments: dict = field(default_factory=dict)


class ValidationError(ValueError):
    pass


class Registry:
    def __init__(self, tools: list[Tool] = ()):
        self.tools: dict[str, Tool] = {}
        for t in tools:
            self.add(t)

    def add(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"duplicate tool {tool.name}")
        p = tool.parameters
        if p.get("type") != "object" or not isinstance(p.get("properties"), dict):
            raise ValueError(f"{tool.name}: parameters must be an object schema with properties")
        for k in p.get("required", []):
            if k not in p["properties"]:
                raise ValueError(f"{tool.name}: required argument {k} is not a property")
        for k, spec in p["properties"].items():
            if "enum" not in spec and spec.get("type") not in TYPES:
                raise ValueError(f"{tool.name}.{k}: unsupported type {spec.get('type')}")
        self.tools[tool.name] = tool

    def openai_tools(self) -> list[dict]:
        return [t.schema() for t in self.tools.values()]

    def errors(self, call: Call) -> list[str]:
        if call.name not in self.tools:
            return [f"unknown tool {call.name!r}"]
        p = self.tools[call.name].parameters
        props, errs = p["properties"], []
        if not isinstance(call.arguments, dict):
            return ["arguments must be an object"]
        for k in p.get("required", []):
            if k not in call.arguments:
                errs.append(f"missing argument {k!r}")
        for k, v in call.arguments.items():
            if k not in props:
                errs.append(f"unexpected argument {k!r}")
                continue
            spec = props[k]
            if "enum" in spec:
                if v not in spec["enum"]:
                    errs.append(f"{k}={v!r} not one of {spec['enum']}")
                continue
            want = TYPES[spec["type"]]
            if isinstance(v, bool) and spec["type"] != "boolean":       # bool is an int in Python
                errs.append(f"{k} should be {spec['type']}, got boolean")
            elif not isinstance(v, want):
                errs.append(f"{k} should be {spec['type']}, got {type(v).__name__}")
        return errs

    def validate(self, call: Call) -> Call:
        errs = self.errors(call)
        if errs:
            raise ValidationError("; ".join(errs))
        return call

    def dispatch(self, call: Call, confirm: Callable[[Call], bool] | None = None):
        tool = self.tools[self.validate(call).name]
        if tool.side_effect and (confirm is None or not confirm(call)):
            return {"status": "needs_confirmation", "call": {"name": call.name, "arguments": call.arguments}}
        if tool.handler is None:
            raise RuntimeError(f"{tool.name} has no handler")
        return tool.handler(**call.arguments)


DEPOTS = ["Leeds", "Bradford", "Dayton", "Columbus"]


def fieldnote_registry() -> Registry:
    """The three tools the Fieldnote assistant uses in Chapter 25's labs (handlers are stubs)."""
    return Registry([
        Tool("lookup_fault_code", "Look up what a fault code means for a type of equipment.",
             {"type": "object", "properties": {"code": {"type": "string", "description": "for example E45"},
                                               "equipment": {"type": "string"}},
              "required": ["code"]},
             handler=lambda code, equipment=None: {"code": code, "meaning": "stub"}),
        Tool("check_stock", "Check how many of a part a depot has in stock.",
             {"type": "object", "properties": {"part": {"type": "string"}, "depot": {"enum": DEPOTS}},
              "required": ["part", "depot"]},
             handler=lambda part, depot: {"part": part, "depot": depot, "in_stock": 0}),
        Tool("book_return_visit", "Book a technician to return to a site on a date.",
             {"type": "object", "properties": {"depot": {"enum": DEPOTS}, "equipment": {"type": "string"},
                                               "date": {"type": "string", "description": "YYYY-MM-DD"},
                                               "minutes": {"type": "integer"}},
              "required": ["depot", "equipment", "date"]},
             handler=lambda **kw: {"booked": True, **kw}, side_effect=True),
    ])

"""Parse tool calls out of model text, in the formats small models actually emit (Chapter 25).

  hermes     <tool_call>{"name": ..., "arguments": {...}}</tool_call>   (Qwen2.5/Qwen3, Hermes, SmolLM2 tool templates)
  json       a bare JSON object {"name": ..., "arguments"|"parameters": {...}}, optionally in a ``` fence
  pythonic   check_stock(part="fan", depot="Leeds")                      (some small models, Llama 3.2 style)
parse(text, fmt) returns a list of Call (several for parallel calls), [] for "no call", or raises ParseError
when the text looks like an attempted call that cannot be read, so the caller can tell "declined" from "broken".
"""
import ast
import json
import re

from .registry import Call


class ParseError(ValueError):
    pass


_HERMES = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _from_obj(o) -> Call:
    if not isinstance(o, dict) or "name" not in o:
        raise ParseError(f"not a call object: {str(o)[:80]}")
    args = o.get("arguments", o.get("parameters", {}))
    if isinstance(args, str):                      # some templates double-encode the arguments
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            raise ParseError(f"arguments string is not JSON: {e}") from e
    return Call(str(o["name"]), args)


def parse_hermes(text: str) -> list[Call]:
    blocks = _HERMES.findall(text)
    if not blocks:
        if "<tool_call>" in text:
            raise ParseError("unclosed <tool_call>")
        return []
    out = []
    for b in blocks:
        try:
            out.append(_from_obj(json.loads(b)))
        except json.JSONDecodeError as e:
            raise ParseError(f"tool_call body is not JSON: {e}") from e
    return out


def parse_json(text: str) -> list[Call]:
    m = _FENCE.search(text)
    body = (m.group(1) if m else text).strip()
    if not body.startswith(("{", "[")):
        if "{" in body and '"name"' in body:
            raise ParseError("call-like JSON embedded in prose")
        return []
    try:
        o = json.loads(body)
    except json.JSONDecodeError as e:
        raise ParseError(f"not JSON: {e}") from e
    return [_from_obj(x) for x in (o if isinstance(o, list) else [o])]


def parse_pythonic(text: str) -> list[Call]:
    body = text.strip().strip("[]")
    if not re.match(r"^[A-Za-z_]\w*\(", body):
        return []
    try:
        tree = ast.parse(f"[{body}]", mode="eval")
    except SyntaxError as e:
        raise ParseError(f"not a Python call: {e}") from e
    out = []
    for node in tree.body.elts:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
            raise ParseError("only name(keyword=value, ...) calls are accepted")
        try:
            out.append(Call(node.func.id, {k.arg: ast.literal_eval(k.value) for k in node.keywords}))
        except ValueError as e:
            raise ParseError(f"argument is not a literal: {e}") from e
    return out


PARSERS = {"hermes": parse_hermes, "json": parse_json, "pythonic": parse_pythonic}


def parse(text: str, fmt: str) -> list[Call]:
    return PARSERS[fmt](text)


def sniff(text: str) -> str | None:
    """Guess the format a reply is in: the check that catches a parser/template mismatch."""
    if "<tool_call>" in text:
        return "hermes"
    t = _FENCE.sub(lambda m: m.group(1), text).strip()
    if t.startswith(("{", "[{")) and '"name"' in t:
        return "json"
    if re.match(r"^\[?[A-Za-z_]\w*\(", t):
        return "pythonic"
    return None

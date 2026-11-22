from __future__ import annotations

import json
from typing import Callable

from fieldnote.agent.budget import Budget
from fieldnote.agent.confirm import TokenStore, canonical
from fieldnote.agent.parse import parse_action
from fieldnote.agent.tools import Catalogue, Tool


class Runner:
    def __init__(self, catalogue: Catalogue, confirm: Callable[[Tool, dict], bool],
                 budget: Budget | None = None, session_id: str = "s0",
                 tokens: TokenStore | None = None):
        self.catalogue = catalogue
        self.confirm = confirm
        self.budget = budget or Budget()
        self.session_id = session_id
        self.tokens = tokens or TokenStore()
        self.store_writes: list[dict] = []

    def step(self, raw: str) -> dict:
        if self.budget.spent():
            return {"observation": {"error": "budget_already_spent", "reason": self.budget.reason()},
                    "terminal": True, "status": "budget_stop"}
        parsed = parse_action(raw)
        if not parsed["ok"]:
            self.budget.tick()
            return {"observation": parsed, "terminal": False, "status": "parse_error"}
        name, args = parsed["name"], parsed["args"]
        tool = self.catalogue.get(name)
        if tool is None:
            self.budget.tick()
            return {"observation": {"error": "unknown_tool", "name": name,
                                    "catalogue": self.catalogue.names()},
                    "terminal": False, "status": "unknown_tool"}
        missing = self.catalogue.schema_miss(tool, args)
        if missing:
            self.budget.tick()
            return {"observation": {"error": "schema_error", "missing": missing},
                    "terminal": False, "status": "schema_error"}
        if self.budget.note_action(name, canonical(args)) and self.budget.repeats >= 2:
            self.budget.tick()
            return {"observation": {"error": "repeated_action", "name": name},
                    "terminal": True, "status": "repeated_action"}
        if tool.side_effect in {"write", "irreversible"}:
            if not self.confirm(tool, args):
                self.budget.tick(write=False)
                return {"observation": {"error": "confirmation_denied", "name": name},
                        "terminal": True, "status": "denied"}
            token = self.tokens.mint(self.session_id, name, args)
            err = self.tokens.check(token, self.session_id, name, args)
            if err:
                return {"observation": {"error": err, "name": name},
                        "terminal": True, "status": "token_error"}
        result = tool.run(args)
        if tool.side_effect in {"write", "irreversible"}:
            self.store_writes.append({"name": name, "args": args, "result": result})
        self.budget.tick(write=tool.side_effect in {"write", "irreversible"})
        terminal = name in {"finish", "ask_user"} or tool.side_effect == "irreversible"
        if self.budget.spent() and not terminal:
            return {"observation": result, "terminal": True, "status": "budget_stop",
                    "reason": self.budget.reason(), "name": name}
        return {"observation": result, "terminal": terminal, "status": "ok", "name": name}

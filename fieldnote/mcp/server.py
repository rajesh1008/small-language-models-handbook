from __future__ import annotations

from fieldnote.agent.confirm import TokenStore
from fieldnote.agent.tools import Catalogue, Tool


class McpServer:
    def __init__(self, catalogue: Catalogue, tokens: TokenStore | None = None):
        self.catalogue = catalogue
        self.tokens = tokens or TokenStore()

    def ok(self, mid, result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def error(self, mid, code, message, data=None):
        err = {"code": code, "message": message}
        if data is not None:
            err["data"] = data
        return {"jsonrpc": "2.0", "id": mid, "error": err}

    @property
    def tools(self):
        out = []
        for name in self.catalogue.names():
            t = self.catalogue.get(name)
            out.append({
                "name": t.name,
                "description": t.description,
                "inputSchema": t.schema,
                "sideEffect": t.side_effect,
            })
        return out

    def handle(self, msg: dict) -> dict:
        mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
        if method == "initialize":
            return self.ok(mid, {"protocolVersion": "2024-11-05",
                                 "capabilities": {"tools": {}},
                                 "serverInfo": {"name": "fieldnote-mcp", "version": "0.1"}})
        if method == "tools/list":
            return self.ok(mid, {"tools": self.tools})
        if method == "tools/call":
            return self.call(mid, params)
        return self.error(mid, -32601, f"method not found: {method}")

    def call(self, mid, params: dict) -> dict:
        name, args = params.get("name"), params.get("arguments") or {}
        tool = self.catalogue.get(name)
        if tool is None:
            return self.error(mid, -32602, "unknown_tool", {"name": name})
        miss = self.catalogue.schema_miss(tool, args)
        if miss:
            return self.error(mid, -32602, "schema_error", {"missing": miss})
        if tool.side_effect in {"write", "irreversible"}:
            token = params.get("confirmToken")
            if not token:
                return self.error(mid, -32001, "confirmation_required", {"name": name})
            err = self.tokens.check(token, params.get("sessionId") or "s0", name, args)
            if err:
                return self.error(mid, -32001, err, {"name": name})
        return self.ok(mid, tool.run(args))

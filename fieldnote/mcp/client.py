from __future__ import annotations

from fieldnote.mcp.server import McpServer


class McpClient:
    """In-process client used by tests. A stdio transport can wrap the same handlers."""

    def __init__(self, server: McpServer, session_id: str = "s0"):
        self.server = server
        self.session_id = session_id
        self._n = 0

    def rpc(self, method: str, params: dict | None = None) -> dict:
        self._n += 1
        msg = {"jsonrpc": "2.0", "id": self._n, "method": method, "params": params or {}}
        resp = self.server.handle(msg)
        if "error" in resp:
            raise RuntimeError(resp["error"])
        return resp["result"]

    def list_tools(self) -> list[dict]:
        return self.rpc("tools/list")["tools"]

    def call(self, name: str, args: dict, confirm_token: str | None = None) -> dict:
        params = {"name": name, "arguments": args, "sessionId": self.session_id}
        if confirm_token:
            params["confirmToken"] = confirm_token
        return self.rpc("tools/call", params)

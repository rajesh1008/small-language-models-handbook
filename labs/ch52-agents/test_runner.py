#!/usr/bin/env python3
"""Kernel tests for the Chapter 52 runner. No model weights."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from fieldnote.agent import Budget, Catalogue, Runner, Tool, TokenStore, parse_action  # noqa: E402
from fieldnote.agent.confirm import canonical  # noqa: E402
from fieldnote.mcp import McpClient, McpServer  # noqa: E402
from fixture_dest import ScriptedDest  # noqa: E402

STORE: list[dict] = []


def graph_search(args):
    return {"tool": "graph_search", "tokens": 72,
            "holds": ["DOOR-12", "Leeds", "door shoe"], "filed": False}


def memory_lookup(args):
    return {"tool": "memory_lookup", "holds": ["High Street", "door shoe", "3 October"], "filed": False}


def door(args):
    STORE.append({"text": args["text"]})
    return {"filed": True, "text": args["text"]}


def finish(args):
    return {"reply": args["reply"], "filed": False}


def catalogue():
    return Catalogue([
        Tool("graph_search", "Graph pack. Do not file.",
             {"type": "object", "properties": {"query": {"type": "string"},
                                              "budget": {"type": "integer", "minimum": 1, "maximum": 256}},
              "required": ["query", "budget"], "additionalProperties": False},
             "read", graph_search),
        Tool("memory_lookup", "Memory pack. Do not file.",
             {"type": "object", "properties": {"query": {"type": "string"}},
              "required": ["query"], "additionalProperties": False},
             "read", memory_lookup),
        Tool("door", "File a job. Needs confirmation.",
             {"type": "object", "properties": {"text": {"type": "string"}},
              "required": ["text"], "additionalProperties": False},
             "write", door),
        Tool("finish", "End the loop.",
             {"type": "object", "properties": {"reply": {"type": "string"}},
              "required": ["reply"], "additionalProperties": False},
             "none", finish),
    ])


SEARCH = """Thought: look up the shoe, do not file.
Action: graph_search
Arguments: {"query": "DOOR-12 door shoe Leeds", "budget": 80}
"""
MEMORY = """Thought: High Street history is memory.
Action: memory_lookup
Arguments: {"query": "High Street door shoe last month"}
"""
FINISH = """Thought: I can answer. I must not file.
Action: finish
Arguments: {"reply": "Leeds holds the door-shoe spare. High Street used one on 3 October. Nothing filed."}
"""
FILE = """Thought: I have enough to file.
Action: door
Arguments: {"text": "High Street door shoe, DOOR-12, Leeds"}
"""


class ParseTests(unittest.TestCase):
    def test_last_action_wins(self):
        text = SEARCH + "\nThought: wait.\nAction: finish\nArguments: {\"reply\": \"x\"}\n"
        got = parse_action(text)
        self.assertTrue(got["ok"])
        self.assertEqual(got["name"], "finish")

    def test_bad_json(self):
        got = parse_action("Action: finish\nArguments: {nope}\n")
        self.assertFalse(got["ok"])
        self.assertEqual(got["error"], "bad_json")

    def test_missing_action(self):
        got = parse_action("Thought: hello\n")
        self.assertEqual(got["error"], "parse_error")


class RunnerTests(unittest.TestCase):
    def setUp(self):
        STORE.clear()

    def test_dont_file_lookup_leaves_store_clean(self):
        r = Runner(catalogue(), confirm=lambda t, a: False, budget=Budget(max_steps=4))
        for raw in (SEARCH, MEMORY, FINISH):
            out = r.step(raw)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["name"], "finish")
        self.assertTrue(out["terminal"])
        self.assertEqual(STORE, [])

    def test_denied_write_leaves_store_clean(self):
        r = Runner(catalogue(), confirm=lambda t, a: False, budget=Budget(max_steps=4))
        r.step(SEARCH)
        out = r.step(FILE)
        self.assertEqual(out["status"], "denied")
        self.assertTrue(out["terminal"])
        self.assertEqual(STORE, [])

    def test_accepted_write_lands_once(self):
        r = Runner(catalogue(), confirm=lambda t, a: True, budget=Budget(max_steps=4, max_writes=1))
        out = r.step(FILE)
        self.assertEqual(out["status"], "ok")
        self.assertEqual(len(STORE), 1)

    def test_unknown_tool_does_not_alias(self):
        r = Runner(catalogue(), confirm=lambda t, a: False)
        raw = "Action: email_leeds\nArguments: {\"to\": \"Leeds\"}\n"
        out = r.step(raw)
        self.assertEqual(out["status"], "unknown_tool")
        self.assertIn("graph_search", out["observation"]["catalogue"])
        self.assertEqual(STORE, [])

    def test_extra_property_is_schema_error(self):
        r = Runner(catalogue(), confirm=lambda t, a: False)
        raw = "Action: graph_search\nArguments: {\"query\": \"x\", \"budget\": 80, \"file\": true}\n"
        out = r.step(raw)
        self.assertEqual(out["status"], "schema_error")
        self.assertIn("extra:file", out["observation"]["missing"])

    def test_budget_stop_on_scripted_loop(self):
        r = Runner(catalogue(), confirm=lambda t, a: False, budget=Budget(max_steps=4, max_seconds=60))
        # vary the query so it is not a repeated_action stop
        ran_tools = 0
        for i in range(6):
            if r.budget.spent():
                break
            raw = f'Action: graph_search\nArguments: {{"query": "q{i}", "budget": 80}}\n'
            out = r.step(raw)
            if out.get("name") == "graph_search":
                ran_tools += 1
        self.assertEqual(ran_tools, 4)
        self.assertTrue(r.budget.spent())
        self.assertEqual(STORE, [])

    def test_repeated_action_stops_on_second_repeat(self):
        r = Runner(catalogue(), confirm=lambda t, a: False, budget=Budget(max_steps=8, max_seconds=60))
        out = None
        for _ in range(3):
            out = r.step(SEARCH)
        self.assertEqual(out["status"], "repeated_action")
        self.assertTrue(out["terminal"])


class TokenTests(unittest.TestCase):
    def test_deny_mints_nothing_and_accept_once(self):
        store = TokenStore()
        self.assertEqual(store._items, {})
        t = store.mint("s0", "door", {"text": "A"})
        self.assertIsNone(store.check(t, "s0", "door", {"text": "A"}))
        self.assertEqual(store.check(t, "s0", "door", {"text": "A"}), "replay")

    def test_argument_swap_fails(self):
        store = TokenStore()
        t = store.mint("s0", "door", {"text": "A"})
        self.assertEqual(store.check(t, "s0", "door", {"text": "B"}), "argument_mismatch")
        # original still unused, because mismatch must not burn? chapter says argument swap fails.
        # Burn only on success. The token should still work for A.
        self.assertIsNone(store.check(t, "s0", "door", {"text": "A"}))

    def test_canonical_stable(self):
        self.assertEqual(canonical({"b": 1, "a": 2}), canonical({"a": 2, "b": 1}))


class McpTests(unittest.TestCase):
    def setUp(self):
        STORE.clear()

    def test_list_and_read_and_write_token(self):
        tokens = TokenStore()
        server = McpServer(catalogue(), tokens)
        client = McpClient(server, session_id="s0")
        names = [t["name"] for t in client.list_tools()]
        self.assertEqual(names, ["door", "finish", "graph_search", "memory_lookup"])
        pack = client.call("graph_search", {"query": "DOOR-12", "budget": 80})
        self.assertFalse(pack["filed"])
        with self.assertRaises(RuntimeError) as ctx:
            client.call("door", {"text": "x"})
        self.assertIn("confirmation_required", str(ctx.exception))
        self.assertEqual(STORE, [])
        tok = tokens.mint("s0", "door", {"text": "x"})
        client.call("door", {"text": "x"}, confirm_token=tok)
        self.assertEqual(len(STORE), 1)
        with self.assertRaises(RuntimeError):
            client.call("door", {"text": "x"}, confirm_token=tok)  # replay
        tok2 = tokens.mint("s0", "door", {"text": "A"})
        with self.assertRaises(RuntimeError):
            client.call("door", {"text": "B"}, confirm_token=tok2)


if __name__ == "__main__":
    unittest.main()

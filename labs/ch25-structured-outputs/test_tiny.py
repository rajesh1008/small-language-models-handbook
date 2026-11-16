"""Tiny tests for Chapter 25: matcher, constrained loop, registry and parsers. No model downloads."""
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1]))
from constrained_json import COMPLETE, FIELDNOTE, FIELDNOTE_UNBOUNDED, INVALID, PREFIX, Matcher, constrained_greedy  # noqa: E402
from fieldnote.tools.parsers import ParseError, parse, sniff  # noqa: E402
from fieldnote.tools.registry import Call, ValidationError, fieldnote_registry  # noqa: E402

GOOD = '{"equipment": "boiler", "depot": "Leeds", "fault_code": "E45", "minutes": 90, "part": "pump seal"}'
NULLS = '{"equipment": null, "depot": null, "fault_code": null, "minutes": null, "part": null}'


class MatcherTests(unittest.TestCase):
    def setUp(self):
        self.m = Matcher(FIELDNOTE)

    def test_complete_records(self):
        self.assertEqual(self.m.check(GOOD), COMPLETE)
        self.assertEqual(self.m.check(NULLS), COMPLETE)
        self.assertEqual(json.loads(GOOD)["minutes"], 90)

    def test_every_prefix_is_prefix(self):
        for s in (GOOD, NULLS):
            for k in range(len(s)):
                self.assertEqual(self.m.check(s[:k]), PREFIX, s[:k])

    def test_invalid(self):
        for bad in ('{"equipment": boiler', '{"equipment": "", ', GOOD.replace("90", '"90"'), GOOD.replace("90", "090"),
                    GOOD + " ", '{"depot": ', GOOD.replace('"boiler"', '"boi\\nler"'), '{"equipment": nul ',
                    GOOD.replace(", ", ",", 1)):
            self.assertEqual(self.m.check(bad), INVALID, bad)


class LoopTests(unittest.TestCase):
    """A toy vocabulary of characters and a few multi-character pieces, with logits that prefer junk."""
    VOCAB = list('{}":, ') + list("abcdefghijklmnopqrstuvwxyz_E0123456789") + ['"equipment"', ': "', "null", "<stop>", "```", "\n"]

    def run_loop(self, seed, max_candidates=None, grammar=FIELDNOTE, filtered=False):
        rng = random.Random(seed)
        stop = self.VOCAB.index("<stop>")

        def step(ids):
            lg = [rng.gauss(0, 1) for _ in self.VOCAB]
            lg[self.VOCAB.index("```")] += 5                     # the model "wants" a code fence
            lg[self.VOCAB.index("\n")] += 4
            return lg
        dec = lambda t: "" if t == stop else self.VOCAB[t]      # noqa: E731
        vt = [dec(t) for t in range(len(self.VOCAB))] if filtered else None
        return constrained_greedy(step, dec, len(self.VOCAB), Matcher(grammar), stop, max_new=400,
                                  max_candidates=max_candidates, vocab_text=vt)

    def test_first_char_filter_changes_cost_not_choice(self):
        for seed in range(10):
            a, b = self.run_loop(seed), self.run_loop(seed, filtered=True)
            self.assertEqual(a[1], b[1])
            self.assertLessEqual(b[2], a[2])

    def test_output_always_valid_and_parses(self):
        for seed in range(20):
            text, _, _ = self.run_loop(seed)
            self.assertEqual(Matcher(FIELDNOTE).check(text), COMPLETE, text)
            rec = json.loads(text)
            self.assertEqual(list(rec), ["equipment", "depot", "fault_code", "minutes", "part"])
            self.assertTrue(rec["minutes"] is None or isinstance(rec["minutes"], int))

    def test_unbounded_string_runs_away(self):
        """Valid at every step, never finished: the model fills a string with its favourite token."""
        text, _, _ = self.run_loop(0, grammar=FIELDNOTE_UNBOUNDED)
        self.assertEqual(Matcher(FIELDNOTE_UNBOUNDED).check(text), PREFIX)
        self.assertGreater(text.count("```"), 50)

    def test_greedy_equals_full_mask(self):
        """Taking the first allowed token in probability order is the argmax of the masked distribution."""
        stop = self.VOCAB.index("<stop>")
        m = Matcher(FIELDNOTE)
        rng = random.Random(7)
        text = '{"equipment": "bo'
        for _ in range(50):
            lg = [rng.gauss(0, 1) for _ in self.VOCAB]
            allowed = [t for t in range(len(self.VOCAB)) if t != stop and m.check(text + self.VOCAB[t]) != INVALID]
            best_masked = max(allowed, key=lambda t: lg[t])
            first = next(t for t in sorted(range(len(self.VOCAB)), key=lambda t: -lg[t]) if t in allowed)
            self.assertEqual(best_masked, first)


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.r = fieldnote_registry()

    def test_valid_and_dispatch(self):
        out = self.r.dispatch(Call("check_stock", {"part": "fan", "depot": "Leeds"}))
        self.assertEqual(out["depot"], "Leeds")

    def test_errors(self):
        self.assertEqual(self.r.errors(Call("nope", {})), ["unknown tool 'nope'"])
        e = self.r.errors(Call("check_stock", {"part": "fan", "depot": "London", "qty": 2}))
        self.assertTrue(any("not one of" in x for x in e) and any("unexpected" in x for x in e))
        e = self.r.errors(Call("book_return_visit", {"depot": "Leeds", "equipment": "lift", "date": "2026-11-20",
                                                     "minutes": "90"}))
        self.assertEqual(e, ["minutes should be integer, got str"])
        self.assertEqual(self.r.errors(Call("check_stock", {"part": "fan"})), ["missing argument 'depot'"])
        with self.assertRaises(ValidationError):
            self.r.validate(Call("check_stock", {"part": True, "depot": "Leeds"}))

    def test_side_effect_needs_confirmation(self):
        c = Call("book_return_visit", {"depot": "Leeds", "equipment": "lift", "date": "2026-11-20"})
        self.assertEqual(self.r.dispatch(c)["status"], "needs_confirmation")
        self.assertTrue(self.r.dispatch(c, confirm=lambda call: True)["booked"])

    def test_openai_format(self):
        names = [t["function"]["name"] for t in self.r.openai_tools()]
        self.assertEqual(names, ["lookup_fault_code", "check_stock", "book_return_visit"])


class ParserTests(unittest.TestCase):
    H = '<tool_call>\n{"name": "check_stock", "arguments": {"part": "fan", "depot": "Leeds"}}\n</tool_call>'
    J = '```json\n{"name": "check_stock", "parameters": {"part": "fan", "depot": "Leeds"}}\n```'
    P = 'check_stock(part="fan", depot="Leeds")'

    def test_each_format(self):
        for text, fmt in ((self.H, "hermes"), (self.J, "json"), (self.P, "pythonic")):
            calls = parse(text, fmt)
            self.assertEqual([(c.name, c.arguments) for c in calls], [("check_stock", {"part": "fan", "depot": "Leeds"})])
            self.assertEqual(sniff(text), fmt)

    def test_mismatch(self):
        """Lab 25b: a Hermes reply read by the wrong parser. The naive parser calls it 'no tool call';
        this library's parsers either say so too (pythonic) or flag it as a broken call (json)."""
        from lab_parser_mismatch import naive_json
        self.assertEqual(naive_json(self.H), [])
        self.assertEqual(parse(self.H, "pythonic"), [])
        with self.assertRaises(ParseError):
            parse(self.H, "json")

    def test_broken_versus_declined(self):
        self.assertEqual(parse("No tool is needed for this.", "hermes"), [])
        with self.assertRaises(ParseError):
            parse('<tool_call>{"name": "check_stock", "arguments": {"part": "fan"', "hermes")
        with self.assertRaises(ParseError):
            parse('{"name": "check_stock", "arguments": {', "json")

    def test_parallel_and_double_encoded(self):
        two = self.H + "\n" + self.H.replace("fan", "belt")
        self.assertEqual([c.arguments["part"] for c in parse(two, "hermes")], ["fan", "belt"])
        enc = '{"name": "check_stock", "arguments": "{\\"part\\": \\"fan\\", \\"depot\\": \\"Leeds\\"}"}'
        self.assertEqual(parse(enc, "json")[0].arguments["depot"], "Leeds")


if __name__ == "__main__":
    unittest.main()

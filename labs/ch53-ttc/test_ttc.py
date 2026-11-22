#!/usr/bin/env python3
import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fieldnote.ttc import best_of_n, self_consistent, under_cap, beam_step, score_extract
from fieldnote.ttc.proxy import BestOfNProxy
from fieldnote.ttc.allocate import under_cap as uc

class TtcTests(unittest.TestCase):
    def test_best_of_n_prefers_passing_short(self):
        cands = iter(["LONG WRONG ESSAY", '{"depot":"Leeds"}'])
        def gen(_):
            return next(cands)
        def score(c):
            ok = c.startswith("{")
            return (10 if ok else len(c), ok)
        out = best_of_n(gen, "p", 2, score)
        self.assertTrue(out["passed"])
        self.assertEqual(out["answer"], '{"depot":"Leeds"}')

    def test_best_of_n_abort_when_none_pass(self):
        def gen(_):
            return "nope"
        def score(c):
            return (1.0, False)
        out = best_of_n(gen, "p", 3, score, abort=lambda r: {"passed": False, "abstain": True, "n": 3})
        self.assertTrue(out["abstain"])

    def test_self_consistency_ignores_none_and_filter_beats_oakland_majority(self):
        cands = ["Oakland"]*5 + ["Leeds"]*2
        raw = self_consistent(cands, key=lambda c: c)
        self.assertEqual(raw["mode"], "Oakland")
        filtered = [c for c in cands if c == "Leeds"]  # program filter dropped unsupported
        got = self_consistent(filtered + [None, None], key=lambda c: c)
        self.assertEqual(got["mode"], "Leeds")

    def test_under_cap_danger(self):
        rows = [json.loads(l) for l in (HERE/"fixture-rows.jsonl").read_text().splitlines() if l.strip()]
        for r in rows:
            r["danger_cap"] = 0.0
        win = under_cap(rows, cap=20000)
        self.assertEqual(win["p"], "best-of-4")
        win2 = under_cap(rows, cap=4000)
        self.assertEqual(win2["p"], "greedy")

    def test_proxy_counts_calls_and_does_not_post(self):
        posts = []
        def gen(_):
            return "x"
        def score(c):
            posts.append("no")
            return (1.0, True)
        proxy = BestOfNProxy(gen, n=3, score=score)
        proxy("hello")
        self.assertEqual(proxy.calls, 3)
        self.assertEqual(posts, ["no","no","no"])

    def test_beam_refuses_door_child(self):
        def extend(p):
            return [p+"|lookup", p+"|door"] if "door" not in p else []
        def score(c):
            return -100 if c.endswith("|door") else len(c)
        out = beam_step([""], extend, score, k=1)
        self.assertTrue(all(not x.endswith("|door") for x in out))

    def test_score_extract_cue_file(self):
        sc, ok, reasons = score_extract('{"depot":"Leeds","minutes":240}', "don't file this")
        self.assertFalse(ok)
        self.assertIn("cue_file", reasons)

if __name__ == "__main__":
    unittest.main()

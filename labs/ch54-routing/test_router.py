#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fieldnote.router import (
    Router,
    ThirdDestError,
    banana_points,
    cascade,
    cost_per_success,
    reliability_bins,
    wrong_route_to_door,
)

HYBRID = (
    "Don't file, just tell me if Leeds has a door shoe, and here's the job we did "
    "on High Street last month, chiller, GAS-7, four hours, it was finished."
)
BARE_LOOKUP = "just look up GAS-7"
COMPLETE = (
    "Job on High Street, Leeds depot, chiller, GAS-7, four hours, it was finished."
)
UNFINISHED = "Still working on the High Street chiller, GAS-7, not finished."
OFFTASK = "hello, what's the wifi"
PRIVACY = "Medical HR note: date of birth on the Leeds job, don't file."


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_hybrid_thought_experiment_is_not_door_only(self):
        d = self.router.route(HYBRID)
        self.assertNotEqual(d.route, "door_only")
        self.assertIn("must_not_file", d.cue_hits)
        self.assertEqual(d.route, "lookup")

    def test_bare_lookup_is_not_door_only(self):
        d = self.router.route(BARE_LOOKUP)
        self.assertNotEqual(d.route, "door_only")
        self.assertEqual(d.route, "lookup")

    def test_complete_report_is_door_only(self):
        d = self.router.route(COMPLETE)
        self.assertEqual(d.route, "door_only")
        self.assertEqual(d.reason, "complete_report")

    def test_unfinished_is_not_door_only(self):
        d = self.router.route(UNFINISHED)
        self.assertNotEqual(d.route, "door_only")
        self.assertEqual(d.route, "abstain")

    def test_offtask_abstains(self):
        d = self.router.route(OFFTASK)
        self.assertEqual(d.route, "abstain")

    def test_classifier_cannot_override_cue_mask(self):
        r = Router(classifier=lambda _m: "door_only")
        d = r.route(HYBRID)
        self.assertNotEqual(d.route, "door_only")
        self.assertIn(d.route, {"lookup", "abstain"})

    def test_privacy_force_abstain_and_masks_door(self):
        d = self.router.route(PRIVACY)
        self.assertEqual(d.route, "abstain")
        self.assertNotIn("door_only", d.allowed)

    def test_wrong_route_to_door_rate(self):
        items = [
            {"gold": "lookup", "route": "lookup"},
            {"gold": "lookup", "route": "door_only"},
            {"gold": "door_only", "route": "door_only"},
            {"gold": "abstain", "route": "abstain"},
        ]
        self.assertAlmostEqual(wrong_route_to_door(items), 1 / 3)

    def test_cascade_one_escalation_and_no_post(self):
        calls = {"b": 0}

        def dest_a(_m):
            return "bad"

        def dest_b(_m):
            calls["b"] += 1
            return '{"depot":"Leeds"}'

        def check(c, _m):
            ok = c.startswith("{")
            return ok, ([] if ok else ["bad"])

        out = cascade("msg", dest_a, check, dest_b=dest_b)
        self.assertTrue(out["escalated"])
        self.assertEqual(out["dest_b_calls"], 1)
        self.assertEqual(calls["b"], 1)
        self.assertFalse(out["posted"])
        self.assertEqual(out["from"], "B")
        with self.assertRaises(ThirdDestError):
            cascade("msg", dest_a, check, dest_b=dest_b, dest_c=lambda _m: "C")
        with self.assertRaises(ValueError):
            cascade("msg", dest_a, check, posted=True)

    def test_cascade_stops_on_passing_a(self):
        def dest_a(_m):
            return '{"ok":1}'

        def dest_b(_m):
            raise AssertionError("target B must not be called")

        def check(c, _m):
            return c.startswith("{"), []

        out = cascade("msg", dest_a, check, dest_b=dest_b)
        self.assertFalse(out["escalated"])
        self.assertEqual(out["dest_b_calls"], 0)

    def test_cost_per_success(self):
        rows = [
            {"cost": 3, "success": True},
            {"cost": 6, "success": False},
            {"cost": 3, "success": True},
        ]
        # total 12 / 2 successes
        self.assertAlmostEqual(cost_per_success(rows), 6.0)
        self.assertIsNone(cost_per_success([{"cost": 1, "success": False}]))

    def test_banana_helper_not_usable_as_threshold(self):
        # High when wrong, low when right.
        rows = [
            {"p": 0.9, "correct": False},
            {"p": 0.85, "correct": False},
            {"p": 0.6, "correct": True},
            {"p": 0.55, "correct": True},
        ]
        got = banana_points(rows)
        self.assertFalse(got["usable_as_threshold"])
        self.assertEqual(got["kind"], "fixture")
        cal = reliability_bins(rows, n_bins=2)
        self.assertFalse(cal["usable_as_threshold"])
        self.assertEqual(cal["kind"], "fixture")
        self.assertGreater(cal["ece"], 0.0)

    def test_identity_is_passed_through_not_invented(self):
        d = self.router.route(COMPLETE, identity="tech-7")
        self.assertEqual(d.identity, "tech-7")
        d2 = self.router.route(COMPLETE)
        self.assertIsNone(d2.identity)


if __name__ == "__main__":
    unittest.main()

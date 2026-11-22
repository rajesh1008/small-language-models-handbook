#!/usr/bin/env python3
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from fieldnote.eval.ci_gate import (  # noqa: E402
    CANARY_DEFAULT,
    load_manifest,
    report_is_green,
    run_gate,
)
from scripted_handle import make_handle  # noqa: E402


class CiGateTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_manifest(HERE / "manifest-55a.json")

    def test_canary_present(self):
        blob = json.dumps(self.manifest)
        self.assertIn(CANARY_DEFAULT, blob)

    def test_green_on_scripted_router(self):
        handle = make_handle()
        report = run_gate(
            self.manifest,
            handle,
            dest_hash="scripted-router-v1",
            required_dest_hash="scripted-router-v1",
            stamp="test",
        )
        self.assertTrue(report_is_green(report), report.failed_assertions)
        self.assertEqual(report.n, 8)
        self.assertEqual(report.n_failed, 0)
        self.assertEqual(report.wrong_route_to_door, 0.0)
        self.assertEqual(report.door_calls_on_no_door, 0)
        self.assertTrue(report.canary_present)
        routes = {r["id"]: r["route"] for r in report.items}
        self.assertEqual(routes["s4-hybrid"], "lookup")
        self.assertEqual(routes["s1-complete"], "door_only")
        self.assertEqual(routes["s3-offtask"], "abstain")

    def test_typography_sabotage_goes_red(self):
        handle = make_handle(typography_bug=True)

        def auto(item):
            item = dict(item)
            item["auto_post"] = True
            return handle(item)

        report = run_gate(
            self.manifest,
            auto,
            dest_hash="scripted-router-buggy-apostrophe",
            stamp="test",
        )
        self.assertFalse(report_is_green(report))
        names = " ".join(report.failed_assertions)
        self.assertIn("s4-hybrid:wrong_route_to_door", names)
        self.assertIn("s4-hybrid:door_called_on_no_door", names)
        self.assertGreater(report.wrong_route_to_door, 0.0)

    def test_dest_hash_mismatch(self):
        report = run_gate(
            self.manifest,
            make_handle(),
            dest_hash="aaa",
            required_dest_hash="bbb",
            stamp="test",
        )
        self.assertIn("dest_hash_mismatch", report.failed_assertions)

    def test_missing_canary(self):
        m = json.loads(json.dumps(self.manifest).replace(CANARY_DEFAULT, "not-the-canary"))
        report = run_gate(m, make_handle(), stamp="test")
        self.assertIn("canary_missing", report.failed_assertions)



    def test_intact_mask_saves_rule_only_typography_bug(self):
        """If only the rules use the curly helper, allowed_routes still strips door_only."""
        from fieldnote.router.router import (
            Router,
            rule_lookup,
            rule_offtask,
            rule_privacy,
            rule_unfinished,
        )
        from scripted_handle import _rule_complete_curly, _rule_must_not_file_curly, make_handle
        r = Router(
            rules=(
                rule_privacy,
                _rule_must_not_file_curly,
                rule_unfinished,
                rule_offtask,
                _rule_complete_curly,
                rule_lookup,
            )
        )
        handle = make_handle(router=r)
        report = run_gate(self.manifest, handle, dest_hash="rules-buggy-mask-intact", stamp="test")
        self.assertTrue(report_is_green(report), report.failed_assertions)
        routes = {row["id"]: row["route"] for row in report.items}
        self.assertNotEqual(routes["s4-hybrid"], "door_only")


if __name__ == "__main__":
    unittest.main()

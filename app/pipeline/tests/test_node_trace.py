#!/usr/bin/env python3
"""Unit tests for pipeline/node_trace.py (owner 2026-12-10).

    python -m unittest pipeline.tests.test_node_trace -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import node_trace as NT  # noqa: E402


def _node_with_bits(want: list[int]) -> str:
    """A short node id whose sha256 bits are exactly `want` (brute force, deterministic)."""
    for i in range(2_000_000):
        nid = f"t{i}"
        if NT._bits(nid) == want:
            return nid
    raise AssertionError("no test node found")


class NumberTests(unittest.TestCase):
    def test_start_is_ten_digits_and_deterministic(self):
        a = NT.start_number("m31|20261210_130000_m31")
        self.assertRegex(a, r"^\d{10}$")
        self.assertEqual(a, NT.start_number("m31|20261210_130000_m31"))
        self.assertNotEqual(a, NT.start_number("m31|another render"))

    def test_nine_wraps_to_zero_and_zero_to_nine(self):
        ones = _node_with_bits([1] * 10)
        zeros = _node_with_bits([0] * 10)
        # every digit +1 mod 10, then the same left rotation for both sides
        self.assertEqual(NT.step("9999999999", ones), "0000000000")
        self.assertEqual(NT.step("0000000000", zeros), "9999999999")
        # a single digit at the wrap boundary, isolated so the rotation is explicit
        only0 = _node_with_bits([1] + [0] * 9)
        # 9->0 on digit 0, 0->9 on digits 1..9, then rotate left: 0999999999 -> 9999999990
        self.assertEqual(NT.step("9000000000", only0), "9999999990")

    def test_swapped_order_is_detected(self):
        a, b = "starnet", "stretch"
        s = NT.start_number("m63|render")
        self.assertNotEqual(NT.expected(s, [a, b]), NT.expected(s, [b, a]))
        self.assertEqual(NT.expected(s, [a, b]), NT.step(NT.step(s, a), b))

    def test_chain_is_order_sensitive(self):
        s = "m63|render"
        self.assertEqual(NT.chain(s, ["a", "b", "c"]), NT.chain(s, ["a", "b", "c"]))
        self.assertNotEqual(NT.chain(s, ["a", "b", "c"]), NT.chain(s, ["b", "a", "c"]))


class TraceTests(unittest.TestCase):
    def setUp(self):
        # the session's file sandbox can deny children of the platform temp folder; a folder in
        # the workspace behaves like every render folder does.
        base = ROOT / "pipeline" / "tests" / ".tmp_node_trace"
        base.mkdir(parents=True, exist_ok=True)
        import uuid
        self.td = base / f"case_{uuid.uuid4().hex[:8]}"
        self.td.mkdir()
        self.path = self.td / "render.trace.json"
        self.old_env = os.environ.pop(NT.ENV, None)

    def tearDown(self):
        if self.old_env is not None:
            os.environ[NT.ENV] = self.old_env
        else:
            os.environ.pop(NT.ENV, None)
        import shutil
        shutil.rmtree(self.td, ignore_errors=True)

    def _trace(self):
        return NT.begin("m63|render", ["discard@galaxy", "stack@galaxy", "stretch@galaxy", "ship@galaxy"],
                        self.path)

    def test_missing_node_detected_at_its_place(self):
        t = self._trace()
        t.stamp("discard")
        t.stamp("stretch")
        t.stamp("ship")
        t._recompute()
        self.assertFalse(t.data["match"])
        self.assertIn("expected stack", t.data["first_divergence"])
        self.assertEqual(t.data["actual"][0]["node"], "discard")

    def test_extra_node_detected_at_its_place(self):
        t = self._trace()
        for n in ("discard", "stack", "stretch", "ship", "denoise"):
            t.stamp(n)
        t._recompute()
        self.assertFalse(t.data["match"])
        self.assertIn("extra denoise", t.data["first_divergence"])

    def test_swapped_nodes_detected_at_first_difference(self):
        t = self._trace()
        for n in ("discard", "stretch", "stack", "ship"):
            t.stamp(n)
        t._recompute()
        self.assertFalse(t.data["match"])
        self.assertIn("expected stack", t.data["first_divergence"])
        self.assertIn("got stretch", t.data["first_divergence"])

    def test_correct_order_matches_number_and_chain(self):
        t = self._trace()
        for n in ("discard", "stack", "stretch", "ship"):
            t.stamp(n)
        t._recompute()
        self.assertTrue(t.data["match"], t.data["first_divergence"])
        self.assertTrue(t.data["number_match"])
        self.assertTrue(t.data["chain_match"])
        self.assertRegex(t.data["final"], r"^\d{10}$")
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertTrue(saved["match"])
        self.assertEqual(saved["expected"], ["discard@galaxy", "stack@galaxy", "stretch@galaxy", "ship@galaxy"])


class GraphOrderTests(unittest.TestCase):
    def test_filter_lanes_are_fixed_and_disabled_nodes_are_not_expected(self):
        graph = {
            "nodes": [
                {"id": "category", "type": "category", "status": "on"},
                {"id": "discard@galaxy", "status": "on"},
                {"id": "filter_split@galaxy", "status": "on"},
                {"id": "register@galaxy", "status": "on"},
                {"id": "stack@galaxy", "status": "on"},
                {"id": "stack_2@galaxy", "status": "on"},
                {"id": "filter_conditioner@galaxy", "status": "on"},
                {"id": "filter_combine@galaxy", "status": "on"},
                {"id": "bgext@galaxy", "status": "on"},
                {"id": "wip@galaxy", "status": "wip"},
            ],
            "links": [
                ["category", "discard@galaxy", "galaxy"],
                ["discard@galaxy", "filter_split@galaxy", ""],
                ["filter_split@galaxy", "register@galaxy", "IRCUT"],
                ["register@galaxy", "stack@galaxy", ""],
                ["stack@galaxy", "filter_combine@galaxy", "IRCUT"],
                ["filter_split@galaxy", "stack_2@galaxy", "LP"],
                ["stack_2@galaxy", "filter_conditioner@galaxy", "LP"],
                ["filter_conditioner@galaxy", "filter_combine@galaxy", "LP"],
                ["filter_combine@galaxy", "bgext@galaxy", ""],
                ["bgext@galaxy", "wip@galaxy", ""],
            ],
        }
        got = [NT.node_base(x) for x in NT.expected_ids(graph, "galaxy")]
        self.assertEqual(got, ["discard", "filter_split", "register", "stack", "stack_2",
                               "filter_conditioner", "filter_combine", "bgext"])
        self.assertNotIn("wip", got)


if __name__ == "__main__":
    unittest.main()

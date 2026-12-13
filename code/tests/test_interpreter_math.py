"""Unit tests for deterministic test cost & deadline feasibility arithmetic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.interpreter import TestTerms, compute_test_feasibility


class TestFeasibilityTests(unittest.TestCase):
    def test_budget_and_deadline_pass(self) -> None:
        tt = TestTerms(
            min_media_per_arm_usd=24.0,
            one_time_fee_usd=10.0,
            start_date="2026-06-05",
            delivery_days=3,
            review_days=2,
            review_by_date="2026-06-10",
        )
        res = compute_test_feasibility(tt, budget_usd=180.0, rollout_allocated_usd=120.0, as_of="2026-06-05")
        self.assertEqual(res["estimated_cost_usd"], 58.0)
        self.assertEqual(res["available_for_test_usd"], 60.0)
        self.assertTrue(res["fits_budget"])
        self.assertEqual(res["result_date"], "2026-06-10")
        self.assertTrue(res["fits_deadline"])
        self.assertTrue(res["fits"])

    def test_deadline_missed_even_if_budget_fits(self) -> None:
        tt = TestTerms(
            min_media_per_arm_usd=20.0,
            one_time_fee_usd=0.0,
            delivery_days=3,
            review_days=4,
            review_by_date="2026-06-11",
        )
        res = compute_test_feasibility(tt, budget_usd=180.0, rollout_allocated_usd=100.0, as_of="2026-06-05")
        self.assertEqual(res["estimated_cost_usd"], 40.0)
        self.assertTrue(res["fits_budget"])
        self.assertEqual(res["result_date"], "2026-06-12")
        self.assertFalse(res["fits_deadline"])
        self.assertFalse(res["fits"])


if __name__ == "__main__":
    unittest.main()

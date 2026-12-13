"""Unit tests for code/core deterministic retrieval, metrics, and allocation rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.allocator import allocate_case
from core.loader import Dataset
from core.metrics import compute_case_metrics
from core.retrieval import get_current_limit


def _make_dataset(
    *,
    scopes=None,
    ads=None,
    ad_limits=None,
    deliveries=None,
    outcomes=None,
    secondary=None,
) -> Dataset:
    ds = Dataset(
        root=Path("."),
        scopes=scopes or [],
        ads=ads or [],
        ad_limits=ad_limits or [],
        deliveries=deliveries or [],
        outcome_reports=outcomes or [],
        secondary_reports=secondary or [],
        ab_tests=[],
        video_segments=[],
        briefs={},
    )
    ds.build_indexes()
    return ds


def _base_request(**overrides) -> dict[str, str]:
    req = {
        "case_id": "c1",
        "campaign_id": "camp1",
        "question": "test",
        "as_of": "2026-06-10",
        "decision_deadline": "2026-06-12",
        "budget_usd": "100",
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }
    req.update(overrides)
    return req


class CoreAllocatorTests(unittest.TestCase):
    def test_superseded_limit_uses_newest_not_min(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 50.0}],
            outcomes=[{"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-03"}],
            secondary=[{"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"}],
            ad_limits=[
                # Older provisional lower cap
                {"limit_id": "l1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 20.0, "remaining_capacity": None, "effective_on": "2026-06-02", "reported_on": "2026-06-02", "reason": "provisional"},
                # Newer signed higher cap supersedes l1
                {"limit_id": "l2", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 80.0, "remaining_capacity": None, "effective_on": "2026-06-06", "reported_on": "2026-06-06", "reason": "signed"},
            ],
        )
        lim = get_current_limit(ds, "s1", "a1", "2026-06-10")
        self.assertIsNotNone(lim)
        self.assertEqual(lim["limit_id"], "l2")
        plan = allocate_case(ds, _base_request(budget_usd="100"))
        self.assertEqual(plan.as_dict(), {("a1", "s1"): 80.0})
        self.assertEqual(plan.unallocated_budget_usd, 20.0)

    def test_limit_effective_after_as_of_ignored(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 50.0}],
            outcomes=[{"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-03"}],
            secondary=[{"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"}],
            ad_limits=[
                {"limit_id": "l1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 40.0, "remaining_capacity": None, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "reason": "current"},
                # Reported before cutoff, but effective AFTER cutoff -> ignored
                {"limit_id": "l2", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 90.0, "remaining_capacity": None, "effective_on": "2026-06-15", "reported_on": "2026-06-09", "reason": "future"},
            ],
        )
        plan = allocate_case(ds, _base_request(budget_usd="100"))
        self.assertEqual(plan.as_dict(), {("a1", "s1"): 40.0})
        self.assertEqual(plan.unallocated_budget_usd, 60.0)

    def test_late_report_ignored(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 50.0}],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-05"},
                {"report_id": "o2", "delivery_id": "d1", "event": "order", "count": 25, "reported_on": "2026-06-11"},
            ],
            secondary=[
                {"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
                {"report_id": "sr2", "delivery_id": "d1", "metric": "return_rate", "numerator": 15, "denominator": 20, "reported_on": "2026-06-12"},
            ],
        )
        metrics = compute_case_metrics(ds, _base_request(budget_usd="100"))
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0].qualifying_outcomes, 10)
        self.assertEqual(metrics[0].secondary_value, 5.0)
        self.assertTrue(metrics[0].meets_limit)

    def test_pending_vs_zero(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[
                {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a_pending", "delivery_date": "2026-06-01", "spend_usd": 50.0},
                {"delivery_id": "d2", "scope_id": "s1", "ad_id": "a_zero", "delivery_date": "2026-06-01", "spend_usd": 50.0},
            ],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-05"},
                {"report_id": "o2", "delivery_id": "d2", "event": "order", "count": 10, "reported_on": "2026-06-05"},
            ],
            secondary=[
                # Pending secondary (null numerator)
                {"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": None, "denominator": None, "reported_on": "2026-06-05"},
                # Confirmed zero secondary (0/20 = 0.0%)
                {"report_id": "sr2", "delivery_id": "d2", "metric": "return_rate", "numerator": 0, "denominator": 20, "reported_on": "2026-06-05"},
            ],
        )
        plan = allocate_case(ds, _base_request(budget_usd="60"))
        by_ad = {m.ad_id: m for m in plan.metrics}
        self.assertEqual(by_ad["a_pending"].secondary_status, "pending")
        self.assertIsNone(by_ad["a_pending"].secondary_value)
        self.assertIsNone(by_ad["a_pending"].meets_limit)

        self.assertEqual(by_ad["a_zero"].secondary_status, "confirmed")
        self.assertEqual(by_ad["a_zero"].secondary_value, 0.0)
        self.assertTrue(by_ad["a_zero"].meets_limit)

        self.assertEqual(plan.as_dict(), {("a_zero", "s1"): 60.0})

    def test_denominator_zero_unavailable_not_fundable(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 50.0}],
            outcomes=[{"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-05"}],
            secondary=[{"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 0, "denominator": 0, "reported_on": "2026-06-05"}],
        )
        plan = allocate_case(ds, _base_request(budget_usd="100"))
        self.assertEqual(plan.metrics[0].secondary_status, "unavailable")
        self.assertIsNone(plan.metrics[0].secondary_value)
        self.assertIsNone(plan.metrics[0].meets_limit)
        self.assertEqual(plan.as_dict(), {})
        self.assertEqual(plan.unallocated_budget_usd, 100.0)

    def test_gte_operator_share_floor(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[
                {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a_low", "delivery_date": "2026-06-01", "spend_usd": 40.0},
                {"delivery_id": "d2", "scope_id": "s1", "ad_id": "a_high", "delivery_date": "2026-06-01", "spend_usd": 60.0},
            ],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 20, "reported_on": "2026-06-05"},
                {"report_id": "o2", "delivery_id": "d2", "event": "order", "count": 10, "reported_on": "2026-06-05"},
            ],
            secondary=[
                {"report_id": "sr1", "delivery_id": "d1", "metric": "share", "numerator": 79, "denominator": 100, "reported_on": "2026-06-05"},
                {"report_id": "sr2", "delivery_id": "d2", "metric": "share", "numerator": 85, "denominator": 100, "reported_on": "2026-06-05"},
            ],
        )
        req = _base_request(secondary_metric="share", secondary_operator=">=", secondary_limit_pct="80", budget_usd="70")
        plan = allocate_case(ds, req)
        by_ad = {m.ad_id: m for m in plan.metrics}
        self.assertFalse(by_ad["a_low"].meets_limit)
        self.assertTrue(by_ad["a_high"].meets_limit)
        self.assertEqual(plan.as_dict(), {("a_high", "s1"): 70.0})

    def test_net_value_nothing_positive_unallocated(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[{"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 100.0}],
            outcomes=[{"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 5, "reported_on": "2026-06-05"}],
            secondary=[{"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 0, "denominator": 10, "reported_on": "2026-06-05"}],
        )
        # Cost per outcome = $20; net unit value = 18 - 2 = $16 < $20 -> negative net value
        req = _base_request(objective="net_value", outcome_value_usd="18", incentive_cost_usd="2", budget_usd="100")
        plan = allocate_case(ds, req)
        self.assertEqual(plan.metrics[0].primary_value, -20.0)  # 5 * 16 - 100 = -20
        self.assertEqual(plan.as_dict(), {})
        self.assertEqual(plan.unallocated_budget_usd, 100.0)

    def test_shared_scope_cap_spillover(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 90.0}],
            deliveries=[
                {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 40.0},
                {"delivery_id": "d2", "scope_id": "s1", "ad_id": "a2", "delivery_date": "2026-06-01", "spend_usd": 50.0},
            ],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 20, "reported_on": "2026-06-05"},
                {"report_id": "o2", "delivery_id": "d2", "event": "order", "count": 10, "reported_on": "2026-06-05"},
            ],
            secondary=[
                {"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
                {"report_id": "sr2", "delivery_id": "d2", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
            ],
            ad_limits=[
                {"limit_id": "l1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 55.0, "remaining_capacity": None, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "reason": "cap"},
            ],
        )
        plan = allocate_case(ds, _base_request(budget_usd="120"))
        self.assertEqual(plan.as_dict(), {("a1", "s1"): 55.0, ("a2", "s1"): 35.0})
        self.assertEqual(plan.unallocated_budget_usd, 30.0)

    def test_reservation_block_net_value_at_most_one(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 200.0}],
            deliveries=[
                {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 100.0},
                {"delivery_id": "d2", "scope_id": "s1", "ad_id": "a2", "delivery_date": "2026-06-01", "spend_usd": 100.0},
            ],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-05"},
                {"report_id": "o2", "delivery_id": "d2", "event": "order", "count": 8, "reported_on": "2026-06-05"},
            ],
            secondary=[
                {"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
                {"report_id": "sr2", "delivery_id": "d2", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
            ],
            ad_limits=[
                {"limit_id": "l1", "scope_id": "s1", "ad_id": "a1", "max_spend_usd": 105.0, "remaining_capacity": None, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "reason": "full block"},
                {"limit_id": "l2", "scope_id": "s1", "ad_id": "a2", "max_spend_usd": 90.0, "remaining_capacity": None, "effective_on": "2026-06-05", "reported_on": "2026-06-05", "reason": "full block"},
            ],
        )
        # a1: floor(105 * 10 / 100) = 10 outcomes * (15 - 1) - 105 = 140 - 105 = +35
        # a2: floor(90 * 8 / 100) = 7 outcomes * (18 - 1) - 90 = 119 - 90 = +29
        req = _base_request(objective="net_value", budget_usd="150", incentive_cost_usd="1")
        plan = allocate_case(
            ds,
            req,
            per_ad_value_usd={"a1": 15.0, "a2": 18.0},
            reservation_block_mode=True,
        )
        self.assertEqual(plan.as_dict(), {("a1", "s1"): 105.0})
        self.assertEqual(plan.unallocated_budget_usd, 45.0)
        self.assertEqual(plan.mode, "reservation_block")

    def test_reservation_block_respects_scope_cap(self) -> None:
        ds = _make_dataset(
            scopes=[{"scope_id": "s1", "case_id": "c1", "eligible": 1, "max_spend_usd": 64.0}],
            deliveries=[
                {"delivery_id": "d1", "scope_id": "s1", "ad_id": "a1", "delivery_date": "2026-06-01", "spend_usd": 60.0},
            ],
            outcomes=[
                {"report_id": "o1", "delivery_id": "d1", "event": "order", "count": 10, "reported_on": "2026-06-05"},
            ],
            secondary=[
                {"report_id": "sr1", "delivery_id": "d1", "metric": "return_rate", "numerator": 1, "denominator": 20, "reported_on": "2026-06-05"},
            ],
        )
        # No ad_limit -> block defaults to budget $120, which exceeds scope cap $64 -> cannot be booked
        req = _base_request(objective="max_confirmed_outcomes", budget_usd="120")
        plan = allocate_case(ds, req, reservation_block_mode=True)
        self.assertEqual(plan.as_dict(), {})
        self.assertEqual(plan.unallocated_budget_usd, 120.0)


if __name__ == "__main__":
    unittest.main()

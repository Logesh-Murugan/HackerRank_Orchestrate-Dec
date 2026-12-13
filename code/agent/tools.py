"""Named tool layer wrapping core retrieval, creative inspection, allocator, and test pricing.

Every call is recorded into the case's trace list for code/traces/<case_id>.json.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.creative import analyze_media_file
from agent.interpreter import TestTerms, compute_test_feasibility
from agent.llm_client import CacheMissError
from core.allocator import AllocationPlan, allocate_case
from core.loader import Dataset, Row
from core.metrics import compute_case_metrics, to_decision_metrics_json
from core.retrieval import (
    get_ab_tests_for_deliveries,
    get_brief_text,
    get_candidate_ads,
    get_current_limit,
    get_deliveries_for_scope,
    get_delivery_bundle,
    get_eligible_scopes,
    get_video_segments_for_deliveries,
    get_visible_limits,
)


def _ms_to_mm_ss(ms: int | float) -> str:
    total_sec = int(round(float(ms) / 1000.0))
    m, s = divmod(max(0, total_sec), 60)
    return f"{m:02d}:{s:02d}"


class ToolRunner:
    """Executes the 9 named tools and logs each call into `trace_events`."""

    def __init__(self, ds: Dataset, request: Row, trace_events: list[dict[str, Any]]) -> None:
        self.ds = ds
        self.request = request
        self.trace_events = trace_events

    def _log(self, tool_name: str, args: dict[str, Any], result_summary: Any) -> Any:
        self.trace_events.append({
            "type": "tool_call",
            "tool": tool_name,
            "args": args,
            "result_summary": result_summary,
        })
        return result_summary

    def get_brief(self) -> str:
        cid = self.request["campaign_id"]
        txt = get_brief_text(self.ds, cid)
        self._log("get_brief", {"campaign_id": cid}, {"chars": len(txt)})
        return txt

    def get_scopes(self) -> list[Row]:
        scopes = get_eligible_scopes(self.ds, self.request["case_id"])
        self._log(
            "get_scopes",
            {"case_id": self.request["case_id"]},
            [{"scope_id": s["scope_id"], "region": s.get("region"), "max_spend_usd": s.get("max_spend_usd")} for s in scopes],
        )
        return scopes

    def query_performance(self) -> list[dict[str, Any]]:
        metrics = compute_case_metrics(self.ds, self.request)
        summary = to_decision_metrics_json(metrics)
        self._log(
            "query_performance",
            {"case_id": self.request["case_id"], "as_of": self.request["as_of"]},
            {"pairs": len(summary)},
        )
        return summary

    def get_limits(self) -> dict[str, Any]:
        as_of = self.request["as_of"]
        visible: list[Row] = []
        active: dict[str, Row] = {}
        for s in get_eligible_scopes(self.ds, self.request["case_id"]):
            sid = s["scope_id"]
            visible.extend(get_visible_limits(self.ds, sid, as_of))
            for d in get_deliveries_for_scope(self.ds, sid, as_of):
                lim = get_current_limit(self.ds, sid, d["ad_id"], as_of)
                if lim is not None:
                    active[f"{d['ad_id']}::{sid}"] = lim
        self._log(
            "get_limits",
            {"case_id": self.request["case_id"], "as_of": as_of},
            {"visible_count": len(visible), "active_count": len(active)},
        )
        return {"visible_limits": visible, "active_limits": active}

    def get_completed_comparisons(self) -> list[dict[str, Any]]:
        as_of = self.request["as_of"]
        dids: set[str] = set()
        for s in get_eligible_scopes(self.ds, self.request["case_id"]):
            for d in get_deliveries_for_scope(self.ds, s["scope_id"], as_of):
                dids.add(d["delivery_id"])
        rows = get_ab_tests_for_deliveries(self.ds, dids, as_of)
        # Group by comparison_id with per-arm metrics visible at as_of
        by_comp: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            bundle = get_delivery_bundle(self.ds, r["delivery_id"], as_of)
            d = bundle["delivery"] if bundle else None
            out_row = None
            sec_row = None
            if bundle:
                ev_rows = [o for o in bundle["outcomes"] if o["event"] == self.request["success_event"]]
                out_row = max(ev_rows, key=lambda x: x["reported_on"]) if ev_rows else None
                sr_rows = [sr for sr in bundle["secondary"] if sr["metric"] == self.request["secondary_metric"]]
                sec_row = max(sr_rows, key=lambda x: x["reported_on"]) if sr_rows else None
            by_comp.setdefault(r["comparison_id"], []).append({
                "comparison_id": r["comparison_id"],
                "arm_id": r["arm_id"],
                "delivery_id": r["delivery_id"],
                "ad_id": d["ad_id"] if d else None,
                "spend_usd": d["spend_usd"] if d else None,
                "outcome_count": out_row["count"] if out_row else None,
                "cost_per_outcome": (
                    round(float(d["spend_usd"]) / int(out_row["count"]), 2)
                    if (d and out_row and out_row["count"] is not None and int(out_row["count"]) > 0)
                    else None
                ),
                "outcome_report_id": out_row["report_id"] if out_row else None,
                "secondary_num": sec_row["numerator"] if sec_row else None,
                "secondary_den": sec_row["denominator"] if sec_row else None,
                "secondary_rate_pct": (
                    round(100.0 * int(sec_row["numerator"]) / int(sec_row["denominator"]), 2)
                    if (sec_row and sec_row["numerator"] is not None and sec_row["denominator"] is not None and int(sec_row["denominator"]) > 0)
                    else None
                ),
                "secondary_report_id": sec_row["report_id"] if sec_row else None,
                "changed_element": r["changed_element"],
                "held_fixed": r["held_fixed"],
                "reported_on": r["reported_on"],
            })
        out = []
        for cid, arms in sorted(by_comp.items()):
            derived: dict[str, Any] = {}
            if len(arms) == 2:
                a0, a1 = arms[0], arms[1]
                if a0["cost_per_outcome"] and a1["cost_per_outcome"]:
                    derived["cpo_diff_usd"] = round(a1["cost_per_outcome"] - a0["cost_per_outcome"], 2)
                    derived["cpo_lift_pct_arm2_vs_arm1"] = round(
                        100.0 * (a1["cost_per_outcome"] - a0["cost_per_outcome"]) / a0["cost_per_outcome"], 2
                    )
                if a0["outcome_count"] and a1["outcome_count"]:
                    derived["outcome_lift_pct_arm2_vs_arm1"] = round(
                        100.0 * (int(a1["outcome_count"]) - int(a0["outcome_count"])) / int(a0["outcome_count"]), 2
                    )
                if a0["secondary_rate_pct"] is not None and a1["secondary_rate_pct"] is not None:
                    derived["secondary_diff_pp"] = round(a1["secondary_rate_pct"] - a0["secondary_rate_pct"], 2)
            out.append({"comparison_id": cid, "arms": arms, "derived_lift": derived})
        self._log(
            "get_completed_comparisons",
            {"case_id": self.request["case_id"], "as_of": as_of},
            {"comparisons": [x["comparison_id"] for x in out]},
        )
        return out

    def get_video_segments(self) -> list[dict[str, Any]]:
        as_of = self.request["as_of"]
        dids: set[str] = set()
        for s in get_eligible_scopes(self.ds, self.request["case_id"]):
            for d in get_deliveries_for_scope(self.ds, s["scope_id"], as_of):
                dids.add(d["delivery_id"])
        raw_segs = get_video_segments_for_deliveries(self.ds, dids, as_of)
        segs: list[dict[str, Any]] = []
        for seg in raw_segs:
            start_ms = int(seg["segment_start_ms"])
            end_ms = int(seg["segment_end_ms"])
            pb_start = int(seg["playbacks_at_start"])
            pb_end = int(seg["playbacks_at_end"])
            cta = seg.get("cta_clicks")
            segs.append({
                "segment_report_id": seg["segment_report_id"],
                "delivery_id": seg["delivery_id"],
                "start_mm_ss": _ms_to_mm_ss(start_ms),
                "end_mm_ss": _ms_to_mm_ss(end_ms),
                "segment_start_ms": start_ms,
                "segment_end_ms": end_ms,
                "playbacks_at_start": pb_start,
                "playbacks_at_end": pb_end,
                "cta_clicks": cta,
                "cta_clicks_per_100_playbacks": (
                    round(100.0 * int(cta) / pb_start, 2) if (cta is not None and pb_start > 0) else None
                ),
                "completion_rate_pct": round(100.0 * pb_end / pb_start, 2) if pb_start > 0 else None,
                "reported_on": seg["reported_on"],
            })
        self._log(
            "get_video_segments",
            {"case_id": self.request["case_id"], "as_of": as_of},
            {"count": len(segs)},
        )
        return segs

    def inspect_creative(self, ad_id: str | None = None, *, skip_media: bool = False) -> list[dict[str, Any]]:
        ads = get_candidate_ads(self.ds, self.request["case_id"], self.request["as_of"])
        if ad_id:
            ads = [a for a in ads if a["ad_id"] == ad_id]
        results: list[dict[str, Any]] = []
        for a in ads:
            mp = (a.get("media_path") or "").strip()
            media_info: dict[str, Any] | None = None
            if mp and not skip_media:
                try:
                    analysis, meta = analyze_media_file(self.ds.root, mp)
                    media_info = {"analysis": analysis.model_dump(), "cache_hit": meta.get("cache_hit", False)}
                except CacheMissError:
                    media_info = {"offline_cache_miss": True}
            results.append({
                "ad_id": a["ad_id"],
                "ad_source": a["ad_source"],
                "brand": a["brand"],
                "cta": a["cta"],
                "ad_copy": a["ad_copy"],
                "media_path": mp,
                "visual_analysis": media_info,
            })
        self._log(
            "inspect_creative",
            {"ad_id": ad_id, "skip_media": skip_media},
            {"ads_inspected": [x["ad_id"] for x in results]},
        )
        return results

    def find_peer_ads(self, delivery_ids: list[str] | None = None) -> list[dict[str, Any]]:
        as_of = self.request["as_of"]
        found: list[dict[str, Any]] = []
        if delivery_ids:
            for did in delivery_ids:
                bundle = get_delivery_bundle(self.ds, did, as_of)
                if bundle:
                    found.append(bundle)
        else:
            # Find any peer ads associated with the same campaign_id
            for a in self.ds.ads_by_campaign.get(self.request["campaign_id"], []):
                if a.get("ad_source") == "peer":
                    found.append({"ad": a})
        self._log(
            "find_peer_ads",
            {"delivery_ids": delivery_ids or []},
            {"count": len(found)},
        )
        return found

    def compute_allocation(self, **kwargs: Any) -> AllocationPlan:
        plan = allocate_case(self.ds, self.request, **kwargs)
        self._log(
            "compute_allocation",
            {"mode_override": kwargs.get("reservation_block_mode", False), "min_outcomes": kwargs.get("min_confirmed_outcomes", 0)},
            {
                "mode": plan.mode,
                "allocations": plan.allocations,
                "unallocated_budget_usd": plan.unallocated_budget_usd,
            },
        )
        return plan

    def price_test(self, test_terms: TestTerms | None, rollout_allocated_usd: float) -> dict[str, Any] | None:
        if test_terms is None or (
            test_terms.min_media_per_arm_usd is None
            and test_terms.review_by_date is None
            and test_terms.delivery_days is None
            and test_terms.review_days is None
        ):
            return None
        res = compute_test_feasibility(
            test_terms,
            budget_usd=float(self.request["budget_usd"]),
            rollout_allocated_usd=rollout_allocated_usd,
            as_of=self.request["as_of"],
        )
        self._log(
            "price_test",
            {"per_arm": test_terms.min_media_per_arm_usd, "fee": test_terms.one_time_fee_usd, "review_by": test_terms.review_by_date},
            res,
        )
        return res

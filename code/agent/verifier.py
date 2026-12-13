"""Deterministic output verifier checking contract, cutoff, IDs, caps, and numeric traceability."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.loader import Dataset, Row
from core.retrieval import get_current_limit, get_eligible_scopes

OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

_JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

_DOLLAR_RX = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
_MMSS_RX = re.compile(r"\b(\d{1,2}):(\d{2})\b")


def _mmss_to_sec(mm: str, ss: str) -> int:
    return int(mm) * 60 + int(ss)


def source_id_exists_and_visible(ds: Dataset, source_id: str, as_of: str, case_id: str) -> bool:
    """Check whether a cited source_id exists in the dataset and is visible at as_of."""
    if not source_id:
        return False
    if source_id == case_id or source_id.startswith("case_"):
        return True
    if source_id == "campaign_brief":
        return True
    if source_id in ds.scope_by_id:
        return True
    if source_id in ds.ad_by_id:
        return True
    if source_id in ds.delivery_by_id:
        return ds.delivery_by_id[source_id]["delivery_date"] <= as_of
    if source_id in ds.ab_tests_by_comparison:
        return any(r["reported_on"] <= as_of for r in ds.ab_tests_by_comparison[source_id])
    # Report IDs & segment IDs & limit IDs
    for o in ds.outcome_reports:
        if o["report_id"] == source_id:
            return o["reported_on"] <= as_of
    for sr in ds.secondary_reports:
        if sr["report_id"] == source_id:
            return sr["reported_on"] <= as_of
    for lim in ds.ad_limits:
        if lim["limit_id"] == source_id:
            return lim["reported_on"] <= as_of
    for seg in ds.video_segments:
        if seg["segment_report_id"] == source_id:
            return seg["reported_on"] <= as_of
    return False


def verify_row(
    ds: Dataset,
    request: Row,
    row: dict[str, str],
    *,
    allowed_numbers: set[float] | None = None,
    require_completed_ab: bool = False,
    require_proposed_test: bool = False,
    require_timestamp: bool = False,
    require_test_pricing: bool = False,
    max_video_seconds: int | None = None,
) -> list[str]:
    """Return a list of concrete error strings (empty list = PASS)."""
    errors: list[str] = []
    cid = request["case_id"]
    as_of = request["as_of"]
    budget = float(request["budget_usd"])

    if row.get("case_id") != cid:
        errors.append(f"case_id mismatch: {row.get('case_id')} != {cid}")

    parsed: dict[str, Any] = {}
    for col in _JSON_COLS:
        raw = row.get(col, "")
        if "\n" in raw or "\r" in raw:
            errors.append(f"{col} contains newline; must be compact single-line JSON")
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            errors.append(f"{col} invalid JSON: {e}")
            continue
        if not isinstance(obj, list):
            errors.append(f"{col} must be a JSON array")
            continue
        if not all(isinstance(x, dict) for x in obj):
            errors.append(f"{col} items must all be JSON objects")
            continue
        parsed[col] = obj

    # Budget reconciliation
    allocs = parsed.get("allocations_json", [])
    try:
        unalloc = float(row.get("unallocated_budget_usd", "0"))
    except ValueError:
        errors.append("unallocated_budget_usd is not numeric")
        unalloc = 0.0
    total_alloc = sum(float(a.get("allocation_usd", 0)) for a in allocs)
    if abs((total_alloc + unalloc) - budget) > 0.02:
        errors.append(f"budget mismatch: allocated {total_alloc} + unallocated {unalloc} != {budget}")

    # Eligibility, scope caps, and pending-never-funded check
    eligible_map = {s["scope_id"]: s for s in get_eligible_scopes(ds, cid)}
    metrics_by_key = {
        (m.get("ad_variant_id"), m.get("scope", {}).get("scope_id")): m
        for m in parsed.get("decision_metrics_json", [])
    }
    scope_used: dict[str, float] = {}
    for a in allocs:
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a.get("allocation_usd", 0))
        if sid not in eligible_map:
            errors.append(f"allocation uses ineligible scope {sid}")
            continue
        scope_used[sid] = scope_used.get(sid, 0.0) + amt
        m = metrics_by_key.get((aid, sid))
        if m is not None:
            if m["primary"]["status"] != "confirmed":
                errors.append(f"allocated pending/unavailable primary metric for {aid} @ {sid}")
            if m["secondary"]["status"] != "confirmed" or m["secondary"]["meets_limit"] is not True:
                errors.append(f"allocated non-passing secondary metric for {aid} @ {sid}")
        lim = get_current_limit(ds, sid, aid, as_of)
        if lim and lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 0.02:
            errors.append(f"allocation {amt} exceeds active ad_limit {lim['max_spend_usd']} for {aid} @ {sid}")
    for sid, used in scope_used.items():
        cap = eligible_map[sid].get("max_spend_usd")
        if cap is not None and used > float(cap) + 0.02:
            errors.append(f"scope {sid} used {used} exceeds cap {cap}")

    # Creative recommendations fields & timestamp bounds
    has_timestamp = False
    for rec in parsed.get("creative_recommendations_json", []):
        for req_k in ("element", "proposed_change"):
            if not str(rec.get(req_k, "")).strip():
                errors.append(f"creative_recommendation missing {req_k}")
        ref_str = str(rec.get("reference", ""))
        for mm, ss in _MMSS_RX.findall(ref_str):
            has_timestamp = True
            sec = _mmss_to_sec(mm, ss)
            if max_video_seconds is not None and sec > max_video_seconds + 1:
                errors.append(
                    f"timestamp {mm}:{ss} ({sec}s) exceeds video duration ({max_video_seconds}s)"
                )

    # Comparisons fields
    comps = parsed.get("comparisons_json", [])
    has_analyzed = False
    has_proposed = False
    has_priced_proposed = False
    for comp in comps:
        st = comp.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"comparison invalid status: {st!r}")
        if not isinstance(comp.get("arms"), list) or len(comp["arms"]) < 2:
            errors.append("comparison must list at least 2 arms")
        if not isinstance(comp.get("varied"), list) or not isinstance(comp.get("held_fixed"), list):
            errors.append("comparison varied and held_fixed must be lists of strings")
        if st == "analyzed":
            has_analyzed = True
            if not comp.get("comparison_id"):
                errors.append("analyzed comparison missing comparison_id")
            if not str(comp.get("finding", "")).strip():
                errors.append("analyzed comparison missing finding")
        elif st == "proposed":
            has_proposed = True
            if comp.get("comparison_id") is not None:
                errors.append("proposed comparison must have comparison_id=null")
            if not str(comp.get("decision_rule", "")).strip():
                errors.append("proposed comparison missing decision_rule")
            if comp.get("estimated_cost_usd") is not None and comp.get("fits_budget") is not None:
                has_priced_proposed = True
    if require_completed_ab and not has_analyzed:
        errors.append("case has completed A/B comparison visible at as_of but comparisons_json lacks status='analyzed'")
    if require_proposed_test and not has_proposed:
        errors.append("question requests a proposed A/B test but comparisons_json lacks status='proposed'")
    if require_test_pricing and not has_priced_proposed:
        errors.append("question gives test prices but proposed comparison is missing estimated_cost_usd/fits_budget")

    # Cited evidence IDs exist and are visible at as_of
    for ev in parsed.get("evidence_refs_json", []):
        sid = str(ev.get("source_id", "")).strip()
        if not source_id_exists_and_visible(ds, sid, as_of, cid):
            errors.append(f"evidence source_id missing or not visible at {as_of}: {sid}")

    # Rationale non-empty & timestamp check
    rationale = str(row.get("rationale", "")).strip()
    if not rationale:
        errors.append("rationale is empty")
    if _MMSS_RX.search(rationale):
        has_timestamp = True
    if require_timestamp and not has_timestamp:
        errors.append("question requests a video timestamp (mm:ss) but none was cited")

    # Light numeric check on dollar amounts in rationale if allowed_numbers supplied
    if allowed_numbers is not None and rationale:
        for m in _DOLLAR_RX.finditer(rationale):
            val = float(m.group(1).replace(",", ""))
            if not any(abs(val - a) <= 0.05 for a in allowed_numbers):
                errors.append(f"untraced dollar figure in rationale: ${val}")

    return errors

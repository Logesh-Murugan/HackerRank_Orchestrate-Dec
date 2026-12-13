"""Deterministic budget allocator operating strictly on cutoff-filtered evidence."""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field
from typing import Any

from .loader import Dataset, Row
from .metrics import AdScopeMetrics, compute_case_metrics
from .retrieval import get_current_limit, get_eligible_scopes

EPS = 1e-9


@dataclass
class AllocationPlan:
    case_id: str
    allocations: list[tuple[str, str, float]]  # (ad_id, scope_id, allocation_usd)
    unallocated_budget_usd: float
    metrics: list[AdScopeMetrics]
    applied_limits: dict[tuple[str, str], Row] = field(default_factory=dict)
    excluded_reasons: dict[tuple[str, str], str] = field(default_factory=dict)
    block_calculations: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "greedy"

    def as_dict(self) -> dict[tuple[str, str], float]:
        return {(ad, sid): amt for ad, sid, amt in self.allocations}


def _clean_usd(val: float) -> float | int:
    rounded = round(val, 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def allocate_case(
    ds: Dataset,
    request: Row,
    *,
    per_ad_value_usd: dict[str, float] | None = None,
    incentive_cost_override: float | None = None,
    blocked_ad_scopes: set[tuple[str, str]] | None = None,
    blocked_ads: set[str] | None = None,
    min_confirmed_outcomes: int = 0,
    scope_cap_overrides: dict[str, float] | None = None,
    reservation_block_mode: bool = False,
    incentive_subtracted_from_per_ad_value: bool = False,
) -> AllocationPlan:
    """Allocate remaining budget deterministically across passing, settled, eligible pairs.

    Supports two modes:
    - Standard greedy mode (default): shared scope caps with spillover, unsupported stays unallocated.
    - Complete-block / reservation-price mode (`reservation_block_mode=True`):
      at most ONE full-priced option, no partial spend.
      projected_outcomes = floor(price * hist_outcomes / hist_spend)
      For net_value: projected_net_value = projected_outcomes * (signed_val - incentive) - price;
      must be > 0 to fund.
    """
    if reservation_block_mode:
        return _allocate_reservation_block(
            ds,
            request,
            per_ad_value_usd=per_ad_value_usd,
            incentive_cost_override=incentive_cost_override,
            blocked_ad_scopes=blocked_ad_scopes,
            blocked_ads=blocked_ads,
            min_confirmed_outcomes=min_confirmed_outcomes,
            incentive_subtracted_from_per_ad_value=incentive_subtracted_from_per_ad_value,
        )

    as_of = request["as_of"]
    objective = request["objective"]
    budget = float(request["budget_usd"])

    scope_caps: dict[str, float] = {}
    for s in get_eligible_scopes(ds, request["case_id"]):
        sid = s["scope_id"]
        cap = float(s["max_spend_usd"]) if s.get("max_spend_usd") is not None else math.inf
        if scope_cap_overrides and sid in scope_cap_overrides:
            cap = min(cap, float(scope_cap_overrides[sid]))
        scope_caps[sid] = cap

    metrics = compute_case_metrics(
        ds,
        request,
        per_ad_value_usd=per_ad_value_usd,
        incentive_cost_override=incentive_cost_override,
    )

    candidates: list[tuple[float, str, str, float]] = []
    applied_limits: dict[tuple[str, str], Row] = {}
    excluded: dict[tuple[str, str], str] = {}

    for m in metrics:
        key = (m.ad_id, m.scope_id)

        if blocked_ads and m.ad_id in blocked_ads:
            excluded[key] = "blocked_ad_restriction"
            continue
        if blocked_ad_scopes and key in blocked_ad_scopes:
            excluded[key] = "blocked_ad_scope_restriction"
            continue

        if m.primary_status != "confirmed":
            excluded[key] = f"primary_{m.primary_status}"
            continue
        if m.secondary_status != "confirmed":
            excluded[key] = f"secondary_{m.secondary_status}"
            continue
        if m.meets_limit is not True:
            excluded[key] = "secondary_limit_failed"
            continue
        if m.qualifying_outcomes is None or m.qualifying_outcomes <= 0 or m.spend_usd <= 0:
            excluded[key] = "no_positive_outcomes_or_spend"
            continue
        if min_confirmed_outcomes and m.qualifying_outcomes < min_confirmed_outcomes:
            excluded[key] = f"below_min_confirmed_outcomes_{min_confirmed_outcomes}"
            continue

        assert m.cost_per_outcome is not None
        cost = m.cost_per_outcome

        if objective == "net_value":
            unit_val = m.net_value_per_outcome if m.net_value_per_outcome is not None else 0.0
            score = unit_val / cost - 1.0
            if score <= 0.0 + EPS:
                excluded[key] = "non_positive_net_value"
                continue
        elif objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            score = 1.0 / cost
        else:
            raise ValueError(f"Unsupported objective: {objective!r}")

        lim = get_current_limit(ds, m.scope_id, m.ad_id, as_of)
        ad_cap = math.inf
        if lim is not None:
            applied_limits[key] = lim
            if lim["max_spend_usd"] is not None:
                ad_cap = float(lim["max_spend_usd"])
            if lim["remaining_capacity"] is not None:
                cap_from_qty = math.floor(int(lim["remaining_capacity"]) * cost + EPS)
                ad_cap = min(ad_cap, float(cap_from_qty))

        if ad_cap <= 0.0:
            excluded[key] = "zero_ad_limit"
            continue

        candidates.append((score, m.ad_id, m.scope_id, ad_cap))

    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))

    left = budget
    used: dict[str, float] = collections.Counter()
    allocations: list[tuple[str, str, float]] = []

    for _score, ad_id, sid, ad_cap in candidates:
        room = scope_caps.get(sid, math.inf) - used[sid]
        amount = min(left, ad_cap, room)
        if amount > EPS:
            allocations.append((ad_id, sid, float(amount)))
            left -= amount
            used[sid] += amount

    return AllocationPlan(
        case_id=request["case_id"],
        allocations=allocations,
        unallocated_budget_usd=round(max(0.0, left), 2),
        metrics=metrics,
        applied_limits=applied_limits,
        excluded_reasons=excluded,
        mode="greedy",
    )


def _allocate_reservation_block(
    ds: Dataset,
    request: Row,
    *,
    per_ad_value_usd: dict[str, float] | None = None,
    incentive_cost_override: float | None = None,
    blocked_ad_scopes: set[tuple[str, str]] | None = None,
    blocked_ads: set[str] | None = None,
    min_confirmed_outcomes: int = 0,
    incentive_subtracted_from_per_ad_value: bool = False,
) -> AllocationPlan:
    """Select at most ONE full-priced reservation/complete block; no partial spend."""
    as_of = request["as_of"]
    objective = request["objective"]
    budget = float(request["budget_usd"])

    csv_ic_raw = str(request.get("incentive_cost_usd", "") or "").strip()
    incentive = (
        float(incentive_cost_override)
        if incentive_cost_override is not None
        else (float(csv_ic_raw) if csv_ic_raw else 0.0)
    )

    metrics = compute_case_metrics(
        ds,
        request,
        per_ad_value_usd=per_ad_value_usd,
        incentive_cost_override=incentive_cost_override,
    )

    applied_limits: dict[tuple[str, str], Row] = {}
    excluded: dict[tuple[str, str], str] = {}
    block_calcs: list[dict[str, Any]] = []
    passing: list[tuple[tuple[float, float, str, str], str, str, float]] = []

    for m in metrics:
        key = (m.ad_id, m.scope_id)
        lim = get_current_limit(ds, m.scope_id, m.ad_id, as_of)
        if lim is not None:
            applied_limits[key] = lim
        price = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else budget
        scope_row = ds.scope_by_id.get(m.scope_id)
        scope_cap = (
            float(scope_row["max_spend_usd"])
            if (scope_row and scope_row.get("max_spend_usd") is not None)
            else math.inf
        )
        qty_cap = math.inf
        if lim and lim.get("remaining_capacity") is not None and m.cost_per_outcome:
            qty_cap = float(math.floor(int(lim["remaining_capacity"]) * m.cost_per_outcome + EPS))

        calc: dict[str, Any] = {
            "ad_id": m.ad_id,
            "scope_id": m.scope_id,
            "limit_id": lim["limit_id"] if lim else None,
            "reservation_price_usd": price,
            "scope_cap_usd": None if math.isinf(scope_cap) else scope_cap,
            "hist_spend_usd": m.spend_usd,
            "hist_outcomes": m.qualifying_outcomes,
            "secondary_value_pct": m.secondary_value,
            "secondary_status": m.secondary_status,
            "meets_limit": m.meets_limit,
            "eligible": False,
            "reason": "",
        }

        if blocked_ads and m.ad_id in blocked_ads:
            calc["reason"] = "blocked_ad_restriction"
        elif blocked_ad_scopes and key in blocked_ad_scopes:
            calc["reason"] = "blocked_ad_scope_restriction"
        elif m.primary_status != "confirmed":
            calc["reason"] = f"primary_{m.primary_status}"
        elif m.secondary_status != "confirmed":
            calc["reason"] = f"secondary_{m.secondary_status}"
        elif m.meets_limit is not True:
            calc["reason"] = "secondary_limit_failed"
        elif m.qualifying_outcomes is None or m.qualifying_outcomes <= 0 or m.spend_usd <= 0:
            calc["reason"] = "no_positive_outcomes_or_spend"
        elif min_confirmed_outcomes and m.qualifying_outcomes < min_confirmed_outcomes:
            calc["reason"] = f"below_min_confirmed_outcomes_{min_confirmed_outcomes}"
        elif price <= 0 or price > budget + EPS or price > scope_cap + EPS or price > qty_cap + EPS:
            calc["reason"] = "price_exceeds_budget_or_cap"
        else:
            proj_outcomes = math.floor((price * m.qualifying_outcomes / m.spend_usd) + EPS)
            calc["projected_outcomes"] = proj_outcomes

            if objective == "net_value":
                raw_val = (
                    float(per_ad_value_usd[m.ad_id])
                    if (per_ad_value_usd and m.ad_id in per_ad_value_usd)
                    else float(request.get("outcome_value_usd") or 0.0)
                )
                unit_val = raw_val if incentive_subtracted_from_per_ad_value else (raw_val - incentive)
                proj_nv = round(proj_outcomes * unit_val - price, 2)
                calc["signed_value_usd"] = raw_val
                calc["incentive_cost_usd"] = incentive
                calc["unit_value_after_incentive_usd"] = round(unit_val, 2)
                calc["projected_net_value_usd"] = proj_nv
                if proj_nv > 0.0 + EPS:
                    calc["eligible"] = True
                    calc["reason"] = "passed"
                    # Rank highest projected net value, then highest outcomes
                    passing.append(((proj_nv, float(proj_outcomes), m.ad_id, m.scope_id), m.ad_id, m.scope_id, price))
                else:
                    calc["reason"] = "non_positive_projected_net_value"
            elif objective == "max_confirmed_outcomes":
                if proj_outcomes > 0:
                    calc["eligible"] = True
                    calc["reason"] = "passed"
                    # Rank highest projected outcomes, then lowest price
                    passing.append(((float(proj_outcomes), -price, m.ad_id, m.scope_id), m.ad_id, m.scope_id, price))
                else:
                    calc["reason"] = "zero_projected_outcomes"
            else:
                # cost_per_outcome fallback in block mode
                proj_cpo = price / proj_outcomes if proj_outcomes > 0 else math.inf
                calc["projected_cpo"] = round(proj_cpo, 2)
                if proj_outcomes > 0:
                    calc["eligible"] = True
                    calc["reason"] = "passed"
                    passing.append(((-proj_cpo, float(proj_outcomes), m.ad_id, m.scope_id), m.ad_id, m.scope_id, price))
                else:
                    calc["reason"] = "zero_projected_outcomes"

        if not calc["eligible"]:
            excluded[key] = calc["reason"]
        block_calcs.append(calc)

    allocations: list[tuple[str, str, float]] = []
    left = budget
    if passing:
        passing.sort(key=lambda x: (-x[0][0], -x[0][1], x[0][2], x[0][3]))
        _rank, best_ad, best_sid, best_price = passing[0]
        allocations.append((best_ad, best_sid, best_price))
        left = budget - best_price

    return AllocationPlan(
        case_id=request["case_id"],
        allocations=allocations,
        unallocated_budget_usd=round(max(0.0, left), 2),
        metrics=metrics,
        applied_limits=applied_limits,
        excluded_reasons=excluded,
        block_calculations=block_calcs,
        mode="reservation_block",
    )


def to_allocations_json(plan: AllocationPlan) -> list[dict[str, Any]]:
    return [
        {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": sid},
            "allocation_usd": _clean_usd(amt),
        }
        for ad_id, sid, amt in plan.allocations
    ]


def build_evidence_refs(ds: Dataset, request: Row, plan: AllocationPlan) -> list[dict[str, str]]:
    """Build evidence_refs_json deterministically from the exact records the ledger used."""
    refs: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(source_id: str, detail: str) -> None:
        if source_id and source_id not in seen:
            seen.add(source_id)
            refs.append({"source_id": source_id, "detail": detail})

    # 1. Request record
    _add(
        request["case_id"],
        f"Budget ${_clean_usd(float(request['budget_usd']))}, objective {request['objective']}, "
        f"limit {request['secondary_metric']} {request['secondary_operator']} {request['secondary_limit_pct']}%, "
        f"as_of {request['as_of']}.",
    )

    # 2. Eligible scopes used in decision_metrics
    used_scope_ids = {m.scope_id for m in plan.metrics}
    for s in get_eligible_scopes(ds, request["case_id"]):
        if s["scope_id"] in used_scope_ids:
            cap_str = f"${_clean_usd(float(s['max_spend_usd']))}" if s.get("max_spend_usd") is not None else "no cap"
            _add(s["scope_id"], f"Eligible scope {s.get('region') or s.get('country')} ({cap_str} cap).")

    # 3. Every outcome report and secondary report used in decision_metrics
    delivery_ids: set[str] = set()
    for m in plan.metrics:
        delivery_ids.update(m.delivery_ids)
        for oid in m.outcome_report_ids:
            status_txt = "pending" if m.primary_status == "pending" else f"{m.qualifying_outcomes} qualifying outcomes"
            _add(oid, f"Outcome report for {m.ad_id} in {m.scope_id}: {status_txt}.")
        for srid in m.secondary_report_ids:
            if m.secondary_status == "pending":
                detail = f"Secondary report for {m.ad_id} in {m.scope_id}: pending."
            elif m.secondary_numerator is not None and m.secondary_denominator is not None:
                detail = (
                    f"{m.secondary_name} for {m.ad_id} in {m.scope_id}: "
                    f"{m.secondary_numerator}/{m.secondary_denominator} ({m.secondary_value}%)."
                )
            else:
                detail = f"Secondary report for {m.ad_id} in {m.scope_id}: {m.secondary_status}."
            _add(srid, detail)

    # 4. Applied ad_limits
    for (ad_id, sid), lim in sorted(plan.applied_limits.items()):
        _add(
            lim["limit_id"],
            f"Active limit for {ad_id} in {sid} (effective {lim['effective_on']}): {lim['reason']}",
        )

    # 5. Any completed A/B comparison visible at as_of touching these deliveries
    comp_ids: set[str] = set()
    for did in delivery_ids:
        for row in ds.ab_tests_by_delivery.get(did, []):
            if row["reported_on"] <= request["as_of"]:
                comp_ids.add(row["comparison_id"])
    for cid in sorted(comp_ids):
        _add(cid, f"Completed A/B comparison {cid} visible by {request['as_of']}.")

    return refs

"""Per-(ad, scope) metric calculation and decision_metrics_json serialization."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any

from .loader import Dataset, Row
from .retrieval import (
    get_deliveries_for_scope,
    get_eligible_scopes,
    get_latest_outcome,
    get_latest_secondary,
)

EPS = 1e-9


def check_secondary_limit(value_pct: float | None, operator: str, limit_pct: float) -> bool | None:
    if value_pct is None:
        return None
    if operator == "<=":
        return value_pct <= limit_pct + EPS
    if operator == ">=":
        return value_pct >= limit_pct - EPS
    raise ValueError(f"Unsupported secondary_operator: {operator!r}")


def _num_or_none(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def _round2(val: float | None) -> float | None:
    return None if val is None else round(float(val), 2)


@dataclass
class AdScopeMetrics:
    ad_id: str
    scope_id: str
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    primary_name: str
    primary_unit: str
    primary_value: float | int | None
    primary_status: str
    secondary_name: str
    secondary_value: float | None
    secondary_status: str
    secondary_operator: str
    secondary_limit: float
    meets_limit: bool | None
    secondary_numerator: int | None
    secondary_denominator: int | None
    cost_per_outcome: float | None
    outcome_report_ids: list[str]
    secondary_report_ids: list[str]
    net_value_per_outcome: float | None = None

    @property
    def is_fundable_base(self) -> bool:
        """True iff both outcome and secondary are confirmed, outcome > 0, spend > 0, and limit passes."""
        return (
            self.primary_status == "confirmed"
            and self.secondary_status == "confirmed"
            and self.meets_limit is True
            and self.qualifying_outcomes is not None
            and self.qualifying_outcomes > 0
            and self.spend_usd > 0
        )


def compute_ad_scope_metrics(
    ds: Dataset,
    request: Row,
    scope_id: str,
    ad_id: str,
    deliveries: list[Row],
    per_ad_value_usd: dict[str, float] | None = None,
    incentive_cost_override: float | None = None,
) -> AdScopeMetrics:
    """Aggregate metrics for one (ad, scope) over its deliveries up to as_of."""
    as_of = request["as_of"]
    objective = request["objective"]
    event = request["success_event"]
    sec_metric = request["secondary_metric"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])

    total_spend = 0.0
    total_outcomes = 0
    outcome_missing = False
    outcome_pending = False
    outcome_report_ids: list[str] = []

    total_num = 0
    total_den = 0
    sec_missing = False
    sec_pending = False
    sec_report_ids: list[str] = []

    for d in deliveries:
        did = d["delivery_id"]
        total_spend += float(d["spend_usd"])

        o = get_latest_outcome(ds, did, event, as_of)
        if o is None:
            outcome_missing = True
        else:
            outcome_report_ids.append(o["report_id"])
            if o["count"] is None:
                outcome_pending = True
            else:
                total_outcomes += int(o["count"])

        sr = get_latest_secondary(ds, did, sec_metric, as_of)
        if sr is None:
            sec_missing = True
        else:
            sec_report_ids.append(sr["report_id"])
            if sr["numerator"] is None or sr["denominator"] is None:
                sec_pending = True
            else:
                total_num += int(sr["numerator"])
                total_den += int(sr["denominator"])

    # Determine outcome status & count
    if outcome_pending:
        out_status = "pending"
        out_count: int | None = None
    elif outcome_missing:
        out_status = "unavailable"
        out_count = None
    else:
        out_status = "confirmed"
        out_count = total_outcomes

    # Exact cost per outcome (unrounded for downstream arithmetic)
    cpo_exact: float | None = None
    if out_status == "confirmed" and out_count is not None and out_count > 0:
        cpo_exact = total_spend / out_count

    # Determine secondary status & rate
    sec_val_exact: float | None = None
    sec_num_out: int | None = None
    sec_den_out: int | None = None
    if sec_pending:
        sec_status = "pending"
    elif sec_missing or total_den == 0:
        sec_status = "unavailable"
    else:
        sec_status = "confirmed"
        sec_num_out = total_num
        sec_den_out = total_den
        sec_val_exact = 100.0 * total_num / total_den

    meets_limit = check_secondary_limit(sec_val_exact, sec_op, sec_limit)

    # Determine primary value, unit, status
    net_val_per_outcome: float | None = None
    if objective == "cost_per_outcome":
        primary_unit = "USD"
        if out_status == "confirmed" and cpo_exact is not None:
            primary_value: float | int | None = _round2(cpo_exact)
            primary_status = "confirmed"
        elif out_status == "confirmed" and out_count == 0:
            primary_value = None
            primary_status = "unavailable"
        else:
            primary_value = None
            primary_status = out_status
    elif objective == "max_confirmed_outcomes":
        primary_unit = "count"
        primary_value = out_count if out_status == "confirmed" else None
        primary_status = out_status
    elif objective == "net_value":
        primary_unit = "USD"
        if per_ad_value_usd and ad_id in per_ad_value_usd:
            unit_value = float(per_ad_value_usd[ad_id])
        else:
            ov = _num_or_none(request.get("outcome_value_usd"))
            ic = (
                float(incentive_cost_override)
                if incentive_cost_override is not None
                else (_num_or_none(request.get("incentive_cost_usd")) or 0.0)
            )
            unit_value = (ov - ic) if ov is not None else 0.0
        net_val_per_outcome = unit_value
        if out_status == "confirmed" and out_count is not None:
            primary_value = _round2(out_count * unit_value - total_spend)
            primary_status = "confirmed"
        else:
            primary_value = None
            primary_status = out_status
    else:
        raise ValueError(f"Unsupported objective: {objective!r}")

    return AdScopeMetrics(
        ad_id=ad_id,
        scope_id=scope_id,
        delivery_ids=[d["delivery_id"] for d in deliveries],
        spend_usd=round(total_spend, 2),
        qualifying_outcomes=out_count,
        primary_name=objective,
        primary_unit=primary_unit,
        primary_value=primary_value,
        primary_status=primary_status,
        secondary_name=sec_metric,
        secondary_value=_round2(sec_val_exact),
        secondary_status=sec_status,
        secondary_operator=sec_op,
        secondary_limit=sec_limit,
        meets_limit=meets_limit,
        secondary_numerator=sec_num_out,
        secondary_denominator=sec_den_out,
        cost_per_outcome=cpo_exact,
        outcome_report_ids=outcome_report_ids,
        secondary_report_ids=sec_report_ids,
        net_value_per_outcome=net_val_per_outcome,
    )


def compute_case_metrics(
    ds: Dataset,
    request: Row,
    per_ad_value_usd: dict[str, float] | None = None,
    incentive_cost_override: float | None = None,
) -> list[AdScopeMetrics]:
    """Compute metrics for EVERY (ad, eligible scope) pair with deliveries up to as_of."""
    as_of = request["as_of"]
    results: list[AdScopeMetrics] = []
    for scope in get_eligible_scopes(ds, request["case_id"]):
        sid = scope["scope_id"]
        by_ad: dict[str, list[Row]] = collections.defaultdict(list)
        for d in get_deliveries_for_scope(ds, sid, as_of):
            by_ad[d["ad_id"]].append(d)
        for ad_id, deliveries in by_ad.items():
            results.append(
                compute_ad_scope_metrics(
                    ds,
                    request,
                    sid,
                    ad_id,
                    deliveries,
                    per_ad_value_usd=per_ad_value_usd,
                    incentive_cost_override=incentive_cost_override,
                )
            )
    return results


def to_decision_metrics_json(metrics: list[AdScopeMetrics]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in metrics:
        sec_obj: dict[str, Any] = {
            "name": m.secondary_name,
            "value": m.secondary_value,
            "unit": "percent",
            "status": m.secondary_status,
            "operator": m.secondary_operator,
            "limit": m.secondary_limit,
            "meets_limit": m.meets_limit,
        }
        if m.secondary_numerator is not None and m.secondary_denominator is not None:
            sec_obj["numerator"] = m.secondary_numerator
            sec_obj["denominator"] = m.secondary_denominator
        out.append(
            {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "spend_usd": m.spend_usd,
                "qualifying_outcomes": m.qualifying_outcomes,
                "primary": {
                    "name": m.primary_name,
                    "value": m.primary_value,
                    "unit": m.primary_unit,
                    "status": m.primary_status,
                },
                "secondary": sec_obj,
            }
        )
    return out

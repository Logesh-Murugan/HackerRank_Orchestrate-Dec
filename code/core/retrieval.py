"""Cutoff-safe (as_of) retrieval helpers over the loaded Dataset."""

from __future__ import annotations

from typing import Any

from .loader import Dataset, Row


def get_brief_text(ds: Dataset, campaign_id: str) -> str:
    return ds.briefs.get(campaign_id, "")


def get_eligible_scopes(ds: Dataset, case_id: str) -> list[Row]:
    """Return case_scopes matching case_id with eligible == 1, in stable order."""
    return [s for s in ds.scopes_by_case.get(case_id, []) if s.get("eligible") == 1]


def get_all_case_scopes(ds: Dataset, case_id: str) -> list[Row]:
    return list(ds.scopes_by_case.get(case_id, []))


def get_deliveries_for_scope(ds: Dataset, scope_id: str, as_of: str) -> list[Row]:
    """Deliveries for a scope strictly on or before as_of."""
    return [d for d in ds.deliveries_by_scope.get(scope_id, []) if d["delivery_date"] <= as_of]


def get_latest_outcome(ds: Dataset, delivery_id: str, event: str, as_of: str) -> Row | None:
    """Latest outcome report for (delivery_id, event) with reported_on <= as_of."""
    rows = [
        o for o in ds.outcomes_by_delivery_event.get((delivery_id, event), [])
        if o["reported_on"] <= as_of
    ]
    return max(rows, key=lambda r: r["reported_on"]) if rows else None


def get_latest_secondary(ds: Dataset, delivery_id: str, metric: str, as_of: str) -> Row | None:
    """Latest secondary report for (delivery_id, metric) with reported_on <= as_of."""
    rows = [
        sr for sr in ds.secondary_by_delivery_metric.get((delivery_id, metric), [])
        if sr["reported_on"] <= as_of
    ]
    return max(rows, key=lambda r: r["reported_on"]) if rows else None


def get_current_limit(ds: Dataset, scope_id: str, ad_id: str, as_of: str) -> Row | None:
    """Newest ad_limits row with BOTH reported_on <= as_of AND effective_on <= as_of.

    Supersedes older records; never returns the minimum across historical records.
    """
    rows = [
        lim for lim in ds.limits_by_scope_ad.get((scope_id, ad_id), [])
        if lim["reported_on"] <= as_of and lim["effective_on"] <= as_of
    ]
    if not rows:
        return None
    return max(rows, key=lambda x: (x["effective_on"], x["reported_on"], x.get("limit_id", "")))


def get_visible_limits(ds: Dataset, scope_id: str, as_of: str) -> list[Row]:
    """All ad_limits rows for a scope visible by as_of (reported_on <= as_of)."""
    return [
        lim for lim in ds.limits_by_scope.get(scope_id, [])
        if lim["reported_on"] <= as_of
    ]


def get_candidate_ads(ds: Dataset, case_id: str, as_of: str) -> list[Row]:
    """Distinct ad records delivered in any eligible scope of the case by as_of."""
    seen: dict[str, Row] = {}
    for scope in get_eligible_scopes(ds, case_id):
        for d in get_deliveries_for_scope(ds, scope["scope_id"], as_of):
            aid = d["ad_id"]
            if aid not in seen and aid in ds.ad_by_id:
                seen[aid] = ds.ad_by_id[aid]
    return list(seen.values())


def get_ab_tests_for_deliveries(ds: Dataset, delivery_ids: set[str], as_of: str) -> list[Row]:
    """Completed A/B comparisons touching any of delivery_ids with reported_on <= as_of."""
    comp_ids: set[str] = set()
    for did in delivery_ids:
        for row in ds.ab_tests_by_delivery.get(did, []):
            if row["reported_on"] <= as_of:
                comp_ids.add(row["comparison_id"])
    out: list[Row] = []
    for cid in sorted(comp_ids):
        for row in ds.ab_tests_by_comparison.get(cid, []):
            if row["reported_on"] <= as_of:
                out.append(row)
    return out


def get_video_segments_for_deliveries(ds: Dataset, delivery_ids: set[str], as_of: str) -> list[Row]:
    out: list[Row] = []
    for did in sorted(delivery_ids):
        for seg in ds.segments_by_delivery.get(did, []):
            if seg["reported_on"] <= as_of:
                out.append(seg)
    return out


def get_delivery_bundle(ds: Dataset, delivery_id: str, as_of: str) -> dict[str, Any] | None:
    """Retrieve a single delivery (including peer deliveries) and its as_of-visible reports."""
    d = ds.delivery_by_id.get(delivery_id)
    if d is None or d["delivery_date"] > as_of:
        return None
    scope = ds.scope_by_id.get(d["scope_id"])
    ad = ds.ad_by_id.get(d["ad_id"])
    outcomes = [o for o in ds.outcomes_by_delivery.get(delivery_id, []) if o["reported_on"] <= as_of]
    secondary = [s for s in ds.secondary_by_delivery.get(delivery_id, []) if s["reported_on"] <= as_of]
    return {
        "delivery": d,
        "scope": scope,
        "ad": ad,
        "outcomes": outcomes,
        "secondary": secondary,
    }


def get_case_context(ds: Dataset, request: Row) -> dict[str, Any]:
    """Assemble all basic as_of-filtered evidence before the interpreter runs."""
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]

    eligible_scopes = get_eligible_scopes(ds, case_id)
    all_scopes = get_all_case_scopes(ds, case_id)
    deliveries: list[Row] = []
    delivery_ids: set[str] = set()
    visible_limits: list[Row] = []
    current_limits: dict[tuple[str, str], Row] = {}

    for s in eligible_scopes:
        sid = s["scope_id"]
        ds_list = get_deliveries_for_scope(ds, sid, as_of)
        deliveries.extend(ds_list)
        delivery_ids.update(d["delivery_id"] for d in ds_list)
        visible_limits.extend(get_visible_limits(ds, sid, as_of))
        for ad_id in {d["ad_id"] for d in ds_list}:
            lim = get_current_limit(ds, sid, ad_id, as_of)
            if lim is not None:
                current_limits[(sid, ad_id)] = lim

    candidate_ads = get_candidate_ads(ds, case_id, as_of)
    ab_tests = get_ab_tests_for_deliveries(ds, delivery_ids, as_of)
    video_segments = get_video_segments_for_deliveries(ds, delivery_ids, as_of)

    return {
        "request": request,
        "brief_text": get_brief_text(ds, campaign_id),
        "eligible_scopes": eligible_scopes,
        "all_scopes": all_scopes,
        "deliveries": deliveries,
        "candidate_ads": candidate_ads,
        "visible_limits": visible_limits,
        "current_limits": current_limits,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
    }

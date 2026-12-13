"""LLM request interpreter: extracts structured constraints & quoted evidence per case.

Supports single-case and batched (default 5 cases/call) execution with:
- Main model: gemini-3.5-flash-lite, fallback: gemini-3.1-flash-lite
- Per-case validation inside batches; retries only missing/invalid cases individually
- Per-case disk cache for fast resume
- High-risk case classifier for reserving 20/day models strictly for risky cases
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm_client import CacheMissError, call_gemini_json
from core.loader import Dataset, Row
from core.retrieval import get_case_context

CASE_CACHE_DIR = CODE_DIR / "cache" / "interpreter_cases"


class PerAdValueTerm(BaseModel):
    ad_id: str
    value_usd: float
    basis: str = Field(description="e.g. signed contribution per qualifying unit, net of returns and credits")
    published_on: str | None = None
    effective_on: str | None = None
    is_visible_at_as_of: bool = Field(
        description="True only if both published_on and effective_on are <= as_of (or unspecified in the request)"
    )
    quote: str = Field(description="Exact quoted sentence from the question or source text")


class ScalarTerm(BaseModel):
    value_usd: float
    quote: str


class MinOutcomesTerm(BaseModel):
    count: int
    quote: str


class ProjectionRule(BaseModel):
    formula_description: str
    round_mode: Literal["floor", "round", "ceil", "none"] = "floor"
    quote: str


class TestTerms(BaseModel):
    min_media_per_arm_usd: float | None = None
    one_time_fee_usd: float = 0.0
    review_by_date: str | None = Field(default=None, description="ISO YYYY-MM-DD if stated")
    start_date: str | None = Field(default=None, description="ISO YYYY-MM-DD if stated; otherwise None")
    delivery_days: int | None = None
    review_days: int | None = None
    recipients_per_arm: int | None = None
    test_scope_hint: str | None = None
    quote: str = ""


class ReferenceDelivery(BaseModel):
    delivery_id: str
    purpose: str = "peer_benchmark"
    quote: str


class Restriction(BaseModel):
    restriction_type: Literal[
        "required_creative",
        "approved_crop",
        "required_copy",
        "store_address",
        "market_match",
        "stock",
        "language_match",
        "other",
    ]
    source_id: str = Field(description="case_id, limit_id, or 'campaign_brief'")
    applies_to_ad_ids: list[str] = Field(default_factory=list)
    applies_to_scope_ids: list[str] = Field(default_factory=list)
    requirement: str
    quote: str


class RequestedOutputs(BaseModel):
    completed_comparison: bool = False
    proposed_test: bool = False
    creative_recommendation: bool = False
    cite_timestamp: bool = False
    benchmark_verdict: bool = False
    go_live_today: bool = False
    forecast: bool = False


class InterpretedConstraints(BaseModel):
    per_ad_value_terms: list[PerAdValueTerm] = Field(default_factory=list)
    incentive_cost_usd: ScalarTerm | None = None
    reservation_price_mode: bool = False
    full_budget_alternatives_at_most_one: bool = False
    no_partial_blocks: bool = False
    reservation_quote: str = ""
    projection_rule: ProjectionRule | None = None
    min_confirmed_outcomes: MinOutcomesTerm | None = None
    test_terms: TestTerms | None = None
    reference_delivery_ids: list[ReferenceDelivery] = Field(default_factory=list)
    restrictions: list[Restriction] = Field(default_factory=list)
    requested_outputs: RequestedOutputs = Field(default_factory=RequestedOutputs)
    notes: str = ""


class BatchItem(BaseModel):
    case_id: str
    constraints: InterpretedConstraints


class BatchInterpretationResponse(BaseModel):
    results: list[BatchItem]


SYSTEM_PROMPT = """You are a strict marketing-request constraint extractor.
Extract ONLY facts explicitly stated in the provided question, campaign brief, or ad_limits reason texts visible at as_of.
Rules:
1. NEVER invent numbers, dates, IDs, or requirements. If not stated, return null / empty list / false.
2. Every extracted item MUST include the exact quoted sentence from its source.
3. For per_ad_value_terms: extract published_on and effective_on (ISO YYYY-MM-DD) when stated. Mark is_visible_at_as_of=false if either date is AFTER as_of. Do NOT omit them—record them and mark is_visible_at_as_of accurately so code can filter them.
4. For reservation_price_mode / full_budget_alternatives_at_most_one / no_partial_blocks: set true only when the question says reservations are full-budget alternatives, "use at most one", "one complete block", or "no partial blocks".
5. For test_terms: extract minimum media per arm, one-time fee, review-by date, start date, delivery days, review/reporting days, and recipients per arm only if stated.
6. For restrictions: inspect the question, active/visible ad_limits reason texts, and campaign brief for placement-approval rules (required creative, approved crop, required copy, store address, wrong market, stock/fulfillment limits, language match). Prefer concrete approval/exclusion constraints over generic campaign descriptions.
7. Set completed_comparison=true ONLY when the request asks about a completed A/B comparison/trial or completed arms.
8. Do NOT compute or output budget allocation amounts. Do NOT recommend funding pending results.
9. Return valid JSON strictly conforming to the provided schema."""


_HIGH_RISK_RX = re.compile(
    r"(signed contribution|per qualifying unit for ad_|full-budget alternatives|no partial blocks|"
    r"one complete block|placement approval|cleared render|delivery_\d+|reservation price)",
    re.I,
)


def is_high_risk_case(request: Row) -> bool:
    """Identify cases worth routing to reserved 20/day models."""
    if request.get("objective") == "net_value" and not str(request.get("outcome_value_usd", "")).strip():
        return True
    return bool(_HIGH_RISK_RX.search(request.get("question", "")))


def _build_case_payload(ctx: dict[str, Any]) -> dict[str, Any]:
    req = ctx["request"]
    scopes_summary = [
        {
            "scope_id": s["scope_id"],
            "country": s["country"],
            "region": s["region"],
            "audience": s["audience"],
            "channel": s["channel"],
            "language": s["language"],
            "max_spend_usd": s["max_spend_usd"],
        }
        for s in ctx["eligible_scopes"]
    ]
    ads_summary = [
        {
            "ad_id": a["ad_id"],
            "ad_source": a["ad_source"],
            "brand": a["brand"],
            "cta": a["cta"],
            "ad_copy": a["ad_copy"],
            "media_path": a["media_path"],
        }
        for a in ctx["candidate_ads"]
    ]
    limits_summary = [
        {
            "limit_id": l["limit_id"],
            "scope_id": l["scope_id"],
            "ad_id": l["ad_id"],
            "max_spend_usd": l["max_spend_usd"],
            "remaining_capacity": l["remaining_capacity"],
            "effective_on": l["effective_on"],
            "reported_on": l["reported_on"],
            "reason": l["reason"],
        }
        for l in ctx["visible_limits"]
    ]
    return {
        "case_id": req["case_id"],
        "campaign_id": req["campaign_id"],
        "as_of": req["as_of"],
        "decision_deadline": req["decision_deadline"],
        "budget_usd": req["budget_usd"],
        "objective": req["objective"],
        "success_event": req["success_event"],
        "outcome_value_usd_csv": req["outcome_value_usd"],
        "incentive_cost_usd_csv": req["incentive_cost_usd"],
        "secondary_metric": req["secondary_metric"],
        "secondary_operator": req["secondary_operator"],
        "secondary_limit_pct": req["secondary_limit_pct"],
        "question": req["question"],
        "campaign_brief": ctx["brief_text"],
        "eligible_scopes": scopes_summary,
        "candidate_ads": ads_summary,
        "visible_ad_limits_at_as_of": limits_summary,
    }


def _save_case_cache(case_id: str, constraints: InterpretedConstraints, meta: dict[str, Any]) -> None:
    CASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CASE_CACHE_DIR / f"{case_id}.json"
    path.write_text(
        json.dumps({"case_id": case_id, "constraints": constraints.model_dump(), "meta": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_case_cache(case_id: str) -> tuple[InterpretedConstraints, dict[str, Any]] | None:
    path = CASE_CACHE_DIR / f"{case_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return InterpretedConstraints.model_validate(data["constraints"]), data.get("meta", {})


def interpret_request(
    ds: Dataset,
    request: Row,
    *,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    use_case_cache: bool = True,
) -> tuple[InterpretedConstraints, dict[str, Any]]:
    """Run basic retrieval first, then 1 cached Gemini call to extract constraints."""
    cid = request["case_id"]
    if use_case_cache:
        hit = _load_case_cache(cid)
        if hit is not None:
            return hit

    ctx = get_case_context(ds, request)
    user_prompt = json.dumps(_build_case_payload(ctx), ensure_ascii=False, indent=2)
    schema = InterpretedConstraints.model_json_schema()

    try:
        resp = call_gemini_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            stage="interpreter_single",
            case_id=cid,
            model=model,
            fallback_models=fallback_models,
            temperature=0.0,
            response_schema=schema,
        )
    except CacheMissError:
        return InterpretedConstraints(notes="offline_cache_miss"), {
            "model": "offline",
            "stage": "offline_cache_miss",
            "offline_cache_miss": True,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
    constraints = InterpretedConstraints.model_validate(resp["parsed"])
    meta = {
        "model": resp["model"],
        "stage": "interpreter_single",
        "batch_size": 1,
        "input_tokens": resp["input_tokens"],
        "output_tokens": resp["output_tokens"],
        "total_tokens": resp["total_tokens"],
    }
    if use_case_cache:
        _save_case_cache(cid, constraints, meta)
    return constraints, meta


def interpret_batch(
    ds: Dataset,
    requests: list[Row],
    *,
    batch_size: int = 5,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    use_case_cache: bool = True,
) -> tuple[dict[str, InterpretedConstraints], dict[str, dict[str, Any]]]:
    """Interpret requests in batches of `batch_size`, validating each case separately.

    Any case missing or invalid in a batch response is retried individually.
    Returns (constraints_by_case_id, token_meta_by_case_id).
    """
    out_constraints: dict[str, InterpretedConstraints] = {}
    out_meta: dict[str, dict[str, Any]] = {}
    pending: list[Row] = []

    for r in requests:
        cid = r["case_id"]
        if use_case_cache:
            hit = _load_case_cache(cid)
            if hit is not None:
                out_constraints[cid], out_meta[cid] = hit
                continue
        pending.append(r)

    schema = BatchInterpretationResponse.model_json_schema()
    total_batches = (len(pending) + batch_size - 1) // batch_size if pending else 0
    for b_idx, start in enumerate(range(0, len(pending), batch_size), 1):
        chunk = pending[start : start + batch_size]
        expected_ids = [r["case_id"] for r in chunk]
        if len(chunk) == 1:
            c, m = interpret_request(ds, chunk[0], model=model, fallback_models=fallback_models, use_case_cache=use_case_cache)
            out_constraints[expected_ids[0]] = c
            out_meta[expected_ids[0]] = m
            print(f"[interpreter] batch {b_idx}/{total_batches} ({expected_ids[0]}) done", flush=True)
            continue

        payloads = [_build_case_payload(get_case_context(ds, r)) for r in chunk]
        user_prompt = (
            f"Interpret the following {len(chunk)} independent marketing requests. "
            f"Return exactly one item in 'results' for each case_id: {expected_ids}.\n\n"
            + json.dumps({"cases": payloads}, ensure_ascii=False, indent=2)
        )
        batch_label = ",".join(expected_ids)
        try:
            resp = call_gemini_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                stage=f"interpreter_batch_{len(chunk)}",
                case_id=batch_label,
                model=model,
                fallback_models=fallback_models,
                temperature=0.0,
                response_schema=schema,
            )
        except CacheMissError:
            for r in chunk:
                cid = r["case_id"]
                c, m = interpret_request(ds, r, model=model, fallback_models=fallback_models, use_case_cache=use_case_cache)
                out_constraints[cid] = c
                out_meta[cid] = m
            print(f"[interpreter] batch {b_idx}/{total_batches} ({expected_ids[0]}..{expected_ids[-1]}) offline", flush=True)
            continue

        # Validate each case separately
        raw_items = resp.get("parsed", {}).get("results", []) if isinstance(resp.get("parsed"), dict) else []
        by_id: dict[str, Any] = {}
        for item in raw_items:
            if isinstance(item, dict) and item.get("case_id") in expected_ids:
                by_id[item["case_id"]] = item.get("constraints")

        n_chunk = len(chunk)
        for r in chunk:
            cid = r["case_id"]
            if cid in by_id:
                try:
                    c = InterpretedConstraints.model_validate(by_id[cid])
                    meta = {
                        "model": resp["model"],
                        "stage": f"interpreter_batch_{n_chunk}",
                        "batch_size": n_chunk,
                        "batch_input_tokens": resp["input_tokens"],
                        "batch_output_tokens": resp["output_tokens"],
                        "batch_total_tokens": resp["total_tokens"],
                        "input_tokens": round(resp["input_tokens"] / n_chunk, 1),
                        "output_tokens": round(resp["output_tokens"] / n_chunk, 1),
                        "total_tokens": round(resp["total_tokens"] / n_chunk, 1),
                    }
                    out_constraints[cid] = c
                    out_meta[cid] = meta
                    if use_case_cache:
                        _save_case_cache(cid, c, meta)
                    continue
                except Exception:
                    pass
            # Retry only the failed/missing case individually
            c, m = interpret_request(ds, r, model=model, fallback_models=fallback_models, use_case_cache=use_case_cache)
            out_constraints[cid] = c
            out_meta[cid] = m
        print(f"[interpreter] batch {b_idx}/{total_batches} ({expected_ids[0]}..{expected_ids[-1]}) done", flush=True)

    return out_constraints, out_meta


def compute_test_feasibility(
    test_terms: TestTerms,
    *,
    budget_usd: float,
    rollout_allocated_usd: float,
    as_of: str,
) -> dict[str, Any]:
    """Deterministic A/B test cost and schedule feasibility check."""
    per_arm = float(test_terms.min_media_per_arm_usd or 0.0)
    one_time = float(test_terms.one_time_fee_usd or 0.0)
    estimated_cost = round(2.0 * per_arm + one_time, 2)
    available = round(float(budget_usd) - float(rollout_allocated_usd), 2)
    fits_budget = estimated_cost <= available + 1e-9

    result_date_str: str | None = None
    fits_deadline: bool | None = None
    if test_terms.delivery_days is not None or test_terms.review_days is not None:
        start_iso = test_terms.start_date or as_of
        start_dt = date.fromisoformat(start_iso)
        total_days = int(test_terms.delivery_days or 0) + int(test_terms.review_days or 0)
        res_dt = start_dt + timedelta(days=total_days)
        result_date_str = res_dt.isoformat()
        if test_terms.review_by_date:
            fits_deadline = res_dt <= date.fromisoformat(test_terms.review_by_date)
    elif test_terms.review_by_date:
        fits_deadline = None

    fits = fits_budget and (fits_deadline if fits_deadline is not None else True)
    return {
        "estimated_cost_usd": estimated_cost,
        "available_for_test_usd": available,
        "fits_budget": fits_budget,
        "result_date": result_date_str,
        "review_by_date": test_terms.review_by_date,
        "fits_deadline": fits_deadline,
        "fits": fits,
    }

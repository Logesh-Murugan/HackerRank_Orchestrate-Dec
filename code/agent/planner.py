"""Batch-of-5 LLM planner writing creative recs, comparisons, extra evidence refs, and rationale.

Never modifies allocations_json, unallocated_budget_usd, or decision_metrics_json.
Validates each case independently; performs at most 1 repair pass on failure, then falls back
to a deterministic ledger-based summary marked in the case trace.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.llm_client import CacheMissError, call_gemini_json
from core.allocator import AllocationPlan

PLANNER_CASE_CACHE_DIR = CODE_DIR / "cache" / "planner_cases"


class CreativeRec(BaseModel):
    ad_variant_id: str | None = None
    element: str
    reference: str = ""
    proposed_change: str
    reason: str = ""
    source_id: str = ""


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class ExtraEvidenceRef(BaseModel):
    source_id: str
    detail: str


class PlannerCaseOutput(BaseModel):
    creative_recommendations: list[CreativeRec] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    extra_evidence_refs: list[ExtraEvidenceRef] = Field(default_factory=list)
    rationale: str = Field(description="2-4 plain sentences grounded strictly in the ledger.")


class PlannerBatchItem(BaseModel):
    case_id: str
    output: PlannerCaseOutput


class PlannerBatchResponse(BaseModel):
    results: list[PlannerBatchItem]


SYSTEM_PROMPT = """You are a precise marketing agency strategist writing recommendations from a verified deterministic ledger.
Rules:
1. NEVER change or contradict allocations, unallocated budget, or decision metrics. Use ONLY numbers from the provided ledger, completed_comparisons (including derived_lift), video_segments (use pre-formatted start_mm_ss/end_mm_ss and cta_clicks_per_100_playbacks verbatim!), and test_pricing.
2. creative_recommendations: include entries with ad_variant_id, element, reference (use EXACT start_mm_ss-end_mm_ss timestamp, image detail, or copy line), proposed_change, reason, and source_id ONLY when the question calls for creative recommendations or edits. NEVER convert milliseconds yourself—always copy start_mm_ss/end_mm_ss verbatim (e.g. 3000 ms is 00:03, NOT 03:00).
3. comparisons:
   - For each completed A/B comparison in completed_comparisons (visible at as_of), emit status="analyzed", the exact comparison_id, exact arm_ids, varied, held_fixed, and a concise finding reporting BOTH primary (cost_per_outcome) and secondary metrics for BOTH arms, derived lift if present, and which arm met the limit. Never credit one element if the test changed several.
   - When the question proposes/requests a new A/B test, emit status="proposed", comparison_id=null, 2 short arm names, exactly ONE varied element, held_fixed list, and decision_rule with both primary and secondary thresholds. If test_pricing is provided, copy estimated_cost_usd, available_for_test_usd, fits_budget, and fits_deadline verbatim.
4. rationale: 2-4 plain, concrete sentences with NO generic filler. MUST:
   - Name the chosen ad_variant_id and scope_id/market (or explicitly state no ad is funded).
   - Cite the deciding numbers from the ledger (spend, outcomes, CPO/net value, secondary rate vs limit).
   - Explain why the tempting alternative loses or is deferred (e.g., failed limit, pending report, higher CPO, superseded/blocked creative).
   - State what would change the plan (e.g., settled pending report, winning A/B test, inventory/limit update).
   - If the question asks for a specific calculation (e.g., CTA clicks per 100 playbacks, lift %, reservation net value, test cost), include that exact computed value in the rationale.
5. Peer benchmark questions: treat a peer delivery as a usable benchmark ONLY if goal, audience, outcome definition, and measurement window are comparable; otherwise explain clearly why it is not comparable.
6. extra_evidence_refs: cite only real source_ids from video_segments, completed_comparisons, peer deliveries, or creatives that you actually referenced in your text.
7. Return valid JSON strictly conforming to the provided schema."""


def _build_planner_case_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    req = bundle["request"]
    plan: AllocationPlan = bundle["plan"]
    return {
        "case_id": req["case_id"],
        "as_of": req["as_of"],
        "decision_deadline": req["decision_deadline"],
        "budget_usd": req["budget_usd"],
        "objective": req["objective"],
        "secondary_metric": req["secondary_metric"],
        "secondary_operator": req["secondary_operator"],
        "secondary_limit_pct": req["secondary_limit_pct"],
        "question": req["question"],
        "requested_outputs": bundle["constraints"].requested_outputs.model_dump(),
        "immutable_allocations": [
            {"ad_variant_id": a, "scope_id": s, "allocation_usd": amt}
            for a, s, amt in plan.allocations
        ],
        "immutable_unallocated_budget_usd": plan.unallocated_budget_usd,
        "allocator_mode": plan.mode,
        "block_calculations": plan.block_calculations,
        "excluded_reasons": {f"{a}::{s}": r for (a, s), r in plan.excluded_reasons.items()},
        "decision_metrics": bundle["decision_metrics_json"],
        "completed_comparisons": bundle["completed_comparisons"],
        "video_segments": bundle["video_segments"][:12],
        "creatives": bundle["creatives"],
        "peer_deliveries": bundle["peer_deliveries"],
        "test_pricing": bundle["test_pricing"],
    }


def _load_planner_case_cache(case_id: str) -> tuple[PlannerCaseOutput, dict[str, Any]] | None:
    path = PLANNER_CASE_CACHE_DIR / f"{case_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return PlannerCaseOutput.model_validate(data["output"]), data.get("meta", {})


def _save_planner_case_cache(case_id: str, output: PlannerCaseOutput, meta: dict[str, Any]) -> None:
    PLANNER_CASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = PLANNER_CASE_CACHE_DIR / f"{case_id}.json"
    path.write_text(
        json.dumps({"case_id": case_id, "output": output.model_dump(), "meta": meta}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def plan_batch(
    bundles: list[dict[str, Any]],
    *,
    batch_size: int = 5,
    max_workers: int = 4,
    model: str | None = None,
    fallback_models: list[str] | None = None,
    use_case_cache: bool = True,
) -> tuple[dict[str, PlannerCaseOutput], dict[str, dict[str, Any]]]:
    """Run the planner in parallel batches (4 workers) with per-case disk caching."""
    outputs: dict[str, PlannerCaseOutput] = {}
    meta: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []

    for b in bundles:
        cid = b["request"]["case_id"]
        if use_case_cache:
            hit = _load_planner_case_cache(cid)
            if hit is not None:
                outputs[cid], meta[cid] = hit
                continue
        pending.append(b)

    schema = PlannerBatchResponse.model_json_schema()
    chunks = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    total_batches = len(chunks)

    def _run_chunk(b_idx: int, chunk: list[dict[str, Any]]) -> dict[str, tuple[PlannerCaseOutput, dict[str, Any]]]:
        expected_ids = [b["request"]["case_id"] for b in chunk]
        payloads = [_build_planner_case_payload(b) for b in chunk]
        user_prompt = (
            f"Write grounded outputs for the following {len(chunk)} independent cases. "
            f"Return exactly one item in 'results' for each case_id: {expected_ids}.\n\n"
            + json.dumps({"cases": payloads}, ensure_ascii=False, indent=2)
        )
        chunk_res: dict[str, tuple[PlannerCaseOutput, dict[str, Any]]] = {}
        try:
            resp = call_gemini_json(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                stage=f"planner_batch_{len(chunk)}",
                case_id=",".join(expected_ids),
                model=model,
                fallback_models=fallback_models,
                temperature=0.0,
                response_schema=schema,
            )
        except CacheMissError:
            for b in chunk:
                cid = b["request"]["case_id"]
                chunk_res[cid] = (
                    fallback_ledger_output(b),
                    {
                        "model": "offline",
                        "stage": "offline_ledger_text",
                        "offline_ledger_text": True,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                    },
                )
            print(f"[planner] batch {b_idx}/{total_batches} ({expected_ids[0]}..{expected_ids[-1]}) offline-ledger", flush=True)
            return chunk_res

        raw_items = resp.get("parsed", {}).get("results", []) if isinstance(resp.get("parsed"), dict) else []
        by_id = {
            item["case_id"]: item.get("output")
            for item in raw_items
            if isinstance(item, dict) and item.get("case_id") in expected_ids
        }
        n_chunk = len(chunk)
        for b in chunk:
            cid = b["request"]["case_id"]
            if cid in by_id:
                try:
                    p_out = PlannerCaseOutput.model_validate(by_id[cid])
                    p_meta = {
                        "model": resp["model"],
                        "stage": f"planner_batch_{n_chunk}",
                        "offline_ledger_text": False,
                        "input_tokens": round(resp["input_tokens"] / n_chunk, 1),
                        "output_tokens": round(resp["output_tokens"] / n_chunk, 1),
                        "total_tokens": round(resp["total_tokens"] / n_chunk, 1),
                    }
                    if use_case_cache:
                        _save_planner_case_cache(cid, p_out, p_meta)
                    chunk_res[cid] = (p_out, p_meta)
                    continue
                except Exception:
                    pass
            single_out, single_meta = repair_single(
                b, errors=["Missing or invalid output in batch response."], model=model, fallback_models=fallback_models
            )
            if use_case_cache and not single_meta.get("offline_ledger_text"):
                _save_planner_case_cache(cid, single_out, single_meta)
            chunk_res[cid] = (single_out, single_meta)
        print(f"[planner] batch {b_idx}/{total_batches} ({expected_ids[0]}..{expected_ids[-1]}) done", flush=True)
        return chunk_res

    if chunks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_run_chunk, idx, ch) for idx, ch in enumerate(chunks, 1)]
            for fut in concurrent.futures.as_completed(futs):
                for cid, (p_out, p_meta) in fut.result().items():
                    outputs[cid] = p_out
                    meta[cid] = p_meta

    return outputs, meta


def repair_single(
    bundle: dict[str, Any],
    *,
    errors: list[str],
    model: str | None = None,
    fallback_models: list[str] | None = None,
) -> tuple[PlannerCaseOutput, dict[str, Any]]:
    """Single repair LLM call with explicit verifier errors."""
    cid = bundle["request"]["case_id"]
    payload = _build_planner_case_payload(bundle)
    user_prompt = (
        f"Fix the following verification errors for {cid}:\n"
        + "\n".join(f"- {e}" for e in errors)
        + "\n\nCase ledger data:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    try:
        resp = call_gemini_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            stage="planner_repair",
            case_id=cid,
            model=model,
            fallback_models=fallback_models,
            temperature=0.0,
            response_schema=PlannerCaseOutput.model_json_schema(),
        )
    except CacheMissError:
        return fallback_ledger_output(bundle), {
            "model": "offline",
            "stage": "offline_ledger_text",
            "offline_ledger_text": True,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
        }
    return PlannerCaseOutput.model_validate(resp["parsed"]), {
        "model": resp["model"],
        "stage": "planner_repair",
        "offline_ledger_text": False,
        "input_tokens": resp["input_tokens"],
        "output_tokens": resp["output_tokens"],
        "total_tokens": resp["total_tokens"],
    }


def fallback_ledger_output(bundle: dict[str, Any]) -> PlannerCaseOutput:
    """Deterministic ledger-based fallback used only if planner + 1 repair still fail."""
    req = bundle["request"]
    plan: AllocationPlan = bundle["plan"]
    if plan.allocations:
        parts = [f"{a} in {s} (${amt:g})" for a, s, amt in plan.allocations]
        rationale = (
            f"Allocated {', '.join(parts)} using settled evidence visible by {req['as_of']} "
            f"under the {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}% limit. "
            f"${plan.unallocated_budget_usd:g} remains unallocated because no additional eligible placement passed."
        )
    else:
        rationale = (
            f"No eligible placement met the objective and {req['secondary_metric']} {req['secondary_operator']} "
            f"{req['secondary_limit_pct']}% limit by {req['as_of']}. "
            f"The full ${plan.unallocated_budget_usd:g} budget remains unallocated pending settled evidence."
        )
    comps: list[ComparisonItem] = []
    for c in bundle.get("completed_comparisons", []):
        arms = [a["arm_id"] for a in c.get("arms", [])]
        if len(arms) >= 2:
            comps.append(ComparisonItem(
                status="analyzed",
                comparison_id=c["comparison_id"],
                arms=arms,
                varied=[c["arms"][0].get("changed_element", "variant change")],
                held_fixed=[c["arms"][0].get("held_fixed", "audience and placement")],
                finding=f"Completed comparison {c['comparison_id']} reported by {c['arms'][0].get('reported_on')}.",
            ))
    return PlannerCaseOutput(
        creative_recommendations=[],
        comparisons=comps,
        extra_evidence_refs=[],
        rationale=rationale,
    )

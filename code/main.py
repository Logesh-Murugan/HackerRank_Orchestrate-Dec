"""End-to-end campaign budget allocation agent CLI.

Usage:
    python code/main.py --dataset dataset --requests dataset/sample_marketing_requests.csv --out sample_pred.csv
    python code/main.py --dataset dataset --requests dataset/marketing_requests.csv --out output.csv --cases case_36,case_59
    python code/main.py --dataset dataset --requests dataset/marketing_requests.csv --out output.csv --limit 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.interpreter import interpret_batch
from agent.llm_client import set_offline_mode
from agent.planner import fallback_ledger_output, plan_batch, repair_single
from agent.tools import ToolRunner
from agent.verifier import OUTPUT_HEADER, source_id_exists_and_visible, verify_row
from core.allocator import build_evidence_refs, to_allocations_json
from core.loader import load_dataset, read_csv_rows
from core.metrics import to_decision_metrics_json

TRACES_DIR = CODE_DIR / "traces"


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _clean_num_str(val: float) -> str:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-9:
        return str(int(round(r)))
    return f"{r:.2f}".rstrip("0").rstrip(".")


def _allowed_numbers_for_case(bundle: dict[str, Any]) -> set[float]:
    nums: set[float] = set()
    req = bundle["request"]
    plan = bundle["plan"]
    nums.add(round(float(req["budget_usd"]), 2))
    nums.add(round(float(plan.unallocated_budget_usd), 2))
    for _a, _s, amt in plan.allocations:
        nums.add(round(float(amt), 2))
    for m in plan.metrics:
        nums.add(round(float(m.spend_usd), 2))
        if m.primary_value is not None:
            nums.add(round(float(m.primary_value), 2))
        if m.cost_per_outcome is not None:
            nums.add(round(float(m.cost_per_outcome), 2))
        if m.net_value_per_outcome is not None:
            nums.add(round(float(m.net_value_per_outcome), 2))
    for bc in plan.block_calculations:
        for k in ("reservation_price_usd", "hist_spend_usd", "projected_net_value_usd", "signed_value_usd", "incentive_cost_usd"):
            if bc.get(k) is not None:
                nums.add(round(float(bc[k]), 2))
    tp = bundle.get("test_pricing")
    if tp:
        for k in ("estimated_cost_usd", "available_for_test_usd"):
            if tp.get(k) is not None:
                nums.add(round(float(tp[k]), 2))
    for comp in bundle.get("completed_comparisons", []):
        for arm in comp.get("arms", []):
            if arm.get("spend_usd") is not None:
                nums.add(round(float(arm["spend_usd"]), 2))
                if arm.get("outcome_count"):
                    nums.add(round(float(arm["spend_usd"]) / float(arm["outcome_count"]), 2))
    # Scope caps and ad limit caps
    for s in bundle.get("scopes", []):
        if s.get("max_spend_usd") is not None:
            nums.add(round(float(s["max_spend_usd"]), 2))
    for lim in bundle.get("limits", {}).get("visible_limits", []):
        if lim.get("max_spend_usd") is not None:
            nums.add(round(float(lim["max_spend_usd"]), 2))
    return nums


def _build_csv_row(
    ds: Any,
    bundle: dict[str, Any],
    planner_out: Any,
) -> dict[str, str]:
    req = bundle["request"]
    plan = bundle["plan"]
    ev_refs = build_evidence_refs(ds, req, plan)
    seen_sids = {e["source_id"] for e in ev_refs}
    for extra in planner_out.extra_evidence_refs:
        if extra.source_id not in seen_sids and source_id_exists_and_visible(ds, extra.source_id, req["as_of"], req["case_id"]):
            ev_refs.append({"source_id": extra.source_id, "detail": extra.detail})
            seen_sids.add(extra.source_id)

    return {
        "case_id": req["case_id"],
        "allocations_json": _compact_json(to_allocations_json(plan)),
        "unallocated_budget_usd": _clean_num_str(plan.unallocated_budget_usd),
        "decision_metrics_json": _compact_json(bundle["decision_metrics_json"]),
        "creative_recommendations_json": _compact_json([c.model_dump() for c in planner_out.creative_recommendations]),
        "comparisons_json": _compact_json([c.model_dump() for c in planner_out.comparisons]),
        "evidence_refs_json": _compact_json(ev_refs),
        "rationale": " ".join(planner_out.rationale.split()),
    }


def write_output_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    """Write output.csv in UTF-8 with LF line endings and exact required header."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_HEADER, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in OUTPUT_HEADER})


def run_pipeline(
    *,
    dataset_dir: Path,
    requests_path: Path,
    out_path: Path,
    cases_filter: set[str] | None = None,
    limit: int | None = None,
    batch_size: int = 5,
    model: str | None = None,
    skip_creative_media: bool = False,
    offline: bool = False,
) -> list[dict[str, str]]:
    set_offline_mode(offline)
    ds = load_dataset(dataset_dir)
    all_reqs = read_csv_rows(requests_path)
    if cases_filter:
        reqs = [r for r in all_reqs if r["case_id"] in cases_filter]
    else:
        reqs = all_reqs
    if limit is not None:
        reqs = reqs[:limit]

    print(f"Loaded {len(reqs)} requests from {requests_path}")

    # Step 1: Batched interpreter (basic retrieval runs first inside interpret_batch)
    constraints_map, interp_meta = interpret_batch(ds, reqs, batch_size=batch_size, model=model)

    # Step 2: Run tools deterministically & assemble bundles + traces
    bundles: list[dict[str, Any]] = []
    traces_by_cid: dict[str, dict[str, Any]] = {}
    for r in reqs:
        cid = r["case_id"]
        trace_events: list[dict[str, Any]] = []
        tr = ToolRunner(ds, r, trace_events)
        brief = tr.get_brief()
        scopes = tr.get_scopes()
        limits = tr.get_limits()
        completed_comps = tr.get_completed_comparisons()
        video_segs = tr.get_video_segments()

        c = constraints_map[cid]
        creatives = tr.inspect_creative(skip_media=skip_creative_media)
        ref_dids = [x.delivery_id for x in c.reference_delivery_ids]
        peer_deliveries = tr.find_peer_ads(ref_dids if ref_dids else None)

        vis_terms = {t.ad_id: t.value_usd for t in c.per_ad_value_terms if t.is_visible_at_as_of}
        per_ad_val = vis_terms if (vis_terms and not r.get("outcome_value_usd", "").strip()) else None
        inc_override = (
            c.incentive_cost_usd.value_usd
            if (c.incentive_cost_usd is not None and not r.get("incentive_cost_usd", "").strip())
            else None
        )
        min_outcomes = c.min_confirmed_outcomes.count if c.min_confirmed_outcomes is not None else 0
        res_mode = bool(c.reservation_price_mode or c.full_budget_alternatives_at_most_one or c.no_partial_blocks)

        plan = tr.compute_allocation(
            per_ad_value_usd=per_ad_val,
            incentive_cost_override=inc_override,
            min_confirmed_outcomes=min_outcomes,
            reservation_block_mode=res_mode,
        )
        dm_json = to_decision_metrics_json(plan.metrics)
        rollout = sum(amt for _, _, amt in plan.allocations)
        test_pricing = tr.price_test(c.test_terms, rollout)

        bundles.append({
            "request": r,
            "constraints": c,
            "brief": brief,
            "scopes": scopes,
            "limits": limits,
            "completed_comparisons": completed_comps,
            "video_segments": video_segs,
            "creatives": creatives,
            "peer_deliveries": peer_deliveries,
            "plan": plan,
            "decision_metrics_json": dm_json,
            "test_pricing": test_pricing,
        })
        traces_by_cid[cid] = {
            "case_id": cid,
            "as_of": r["as_of"],
            "tool_calls": trace_events,
            "interpreter_meta": interp_meta.get(cid, {}),
            "verifier_errors_initial": [],
            "repair_attempted": False,
            "verifier_errors_after_repair": [],
            "fallback_used": False,
        }

    # Step 3: Batched planner (batch_size=5)
    planner_outs, planner_meta = plan_batch(bundles, batch_size=batch_size, model=model)

    # Step 4: Verify each case; 1 repair pass; fallback if still failing
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    final_rows: list[dict[str, str]] = []
    pass_count = repaired_count = fallback_count = offline_ledger_count = cached_model_count = 0

    for b in bundles:
        cid = b["request"]["case_id"]
        trace = traces_by_cid[cid]
        p_meta = planner_meta.get(cid, {})
        trace["planner_meta"] = p_meta
        trace["offline_ledger_text"] = bool(p_meta.get("offline_ledger_text"))
        p_out = planner_outs[cid]
        row = _build_csv_row(ds, b, p_out)
        allowed = _allowed_numbers_for_case(b)
        require_ab = bool(b["completed_comparisons"])
        ro = b["constraints"].requested_outputs
        require_proposed = bool(ro.proposed_test)
        require_ts = bool(ro.cite_timestamp and b["video_segments"])
        require_tp = bool(b["test_pricing"] is not None and ro.proposed_test)
        max_vid_sec = (
            int(round(max(s["segment_end_ms"] for s in b["video_segments"]) / 1000.0))
            if b["video_segments"]
            else None
        )
        errs = verify_row(
            ds,
            b["request"],
            row,
            allowed_numbers=allowed,
            require_completed_ab=require_ab,
            require_proposed_test=require_proposed,
            require_timestamp=require_ts,
            require_test_pricing=require_tp,
            max_video_seconds=max_vid_sec,
        )
        trace["verifier_errors_initial"] = errs

        if errs and not trace["offline_ledger_text"]:
            trace["repair_attempted"] = True
            rep_out, rep_meta = repair_single(b, errors=errs, model=model)
            trace["repair_meta"] = rep_meta
            if rep_meta.get("offline_ledger_text"):
                trace["offline_ledger_text"] = True
            row = _build_csv_row(ds, b, rep_out)
            errs2 = verify_row(
                ds,
                b["request"],
                row,
                allowed_numbers=allowed,
                require_completed_ab=require_ab,
                require_proposed_test=require_proposed,
                require_timestamp=require_ts,
                require_test_pricing=require_tp,
                max_video_seconds=max_vid_sec,
            )
            trace["verifier_errors_after_repair"] = errs2
            if errs2 and not trace["offline_ledger_text"]:
                fb_out = fallback_ledger_output(b)
                row = _build_csv_row(ds, b, fb_out)
                trace["fallback_used"] = True
                fallback_count += 1
            elif not trace["offline_ledger_text"]:
                repaired_count += 1
        elif not errs and not trace["offline_ledger_text"]:
            pass_count += 1

        if trace["offline_ledger_text"]:
            offline_ledger_count += 1
        else:
            cached_model_count += 1

        (TRACES_DIR / f"{cid}.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        final_rows.append(row)

    write_output_csv(final_rows, out_path)
    print(
        f"Wrote {len(final_rows)} rows to {out_path} "
        f"(pass={pass_count}, repaired={repaired_count}, fallback={fallback_count}, "
        f"cached_model_text={cached_model_count}, offline_ledger_text={offline_ledger_count})",
        flush=True,
    )
    return final_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--requests", default="dataset/marketing_requests.csv")
    ap.add_argument("--out", default="output.csv")
    ap.add_argument("--cases", default=None, help="Comma-separated case_ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--skip-creative-media", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Zero network calls; use caches and ledger fallback.")
    args = ap.parse_args()

    cases_filter = {c.strip() for c in args.cases.split(",") if c.strip()} if args.cases else None
    run_pipeline(
        dataset_dir=Path(args.dataset),
        requests_path=Path(args.requests),
        out_path=Path(args.out),
        cases_filter=cases_filter,
        limit=args.limit,
        batch_size=args.batch_size,
        model=args.model,
        skip_creative_media=args.skip_creative_media,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()

"""Score generated output CSV (or direct core allocation output) against sample_output.csv.

Usage:
    python code/evaluation/score_samples.py [--pred path/to/pred.csv] [--dataset dataset]
If --pred is omitted, runs code/core directly on sample_marketing_requests.csv and scores
allocations, unallocated_budget_usd, and decision_metrics_json (with empty text/comparison/evidence columns).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.allocator import allocate_case, build_evidence_refs, to_allocations_json
from core.loader import load_dataset, read_csv_rows
from core.metrics import to_decision_metrics_json


def _alloc_map(rows_json: str) -> dict[tuple[str, str], float]:
    items = json.loads(rows_json) if rows_json else []
    return {
        (x["ad_variant_id"], x["scope"]["scope_id"]): round(float(x["allocation_usd"]), 2)
        for x in items
    }


def _metrics_map(rows_json: str) -> dict[tuple[str, str], dict[str, Any]]:
    items = json.loads(rows_json) if rows_json else []
    return {
        (x["ad_variant_id"], x["scope"]["scope_id"]): x
        for x in items
    }


def _num_close(a: Any, b: Any, tol: float = 0.01) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol + 1e-9


def _comp_ids(rows_json: str) -> set[str]:
    items = json.loads(rows_json) if rows_json else []
    return {str(x["comparison_id"]) for x in items if x.get("comparison_id")}


def _evidence_ids(rows_json: str) -> set[str]:
    items = json.loads(rows_json) if rows_json else []
    return {str(x["source_id"]) for x in items if x.get("source_id")}


def score(pred_rows: dict[str, dict[str, str]], gold_rows: dict[str, dict[str, str]]) -> dict[str, Any]:
    n = len(gold_rows)
    alloc_exact = 0
    alloc_misses: list[str] = []
    unalloc_exact = 0
    unalloc_misses: list[str] = []

    pair_total = 0
    pair_present = 0
    prim_val_ok = 0
    prim_status_ok = 0
    sec_val_ok = 0
    sec_status_ok = 0
    sec_meets_ok = 0
    metric_mismatches: list[str] = []

    comp_gold_total = 0
    comp_exact_cases = 0
    ev_prec_sum = 0.0
    ev_rec_sum = 0.0

    for cid, g in gold_rows.items():
        p = pred_rows.get(cid)
        if p is None:
            alloc_misses.append(cid)
            unalloc_misses.append(cid)
            continue

        # 1. allocations exact
        if _alloc_map(p["allocations_json"]) == _alloc_map(g["allocations_json"]):
            alloc_exact += 1
        else:
            alloc_misses.append(cid)

        # 2. unallocated exact
        if round(float(p["unallocated_budget_usd"]), 2) == round(float(g["unallocated_budget_usd"]), 2):
            unalloc_exact += 1
        else:
            unalloc_misses.append(cid)

        # 3. decision_metrics_json
        gm = _metrics_map(g["decision_metrics_json"])
        pm = _metrics_map(p["decision_metrics_json"])
        for key, gx in gm.items():
            pair_total += 1
            px = pm.get(key)
            if px is None:
                metric_mismatches.append(f"{cid} {key}: missing")
                continue
            pair_present += 1
            if _num_close(px["primary"]["value"], gx["primary"]["value"], 0.01):
                prim_val_ok += 1
            else:
                metric_mismatches.append(f"{cid} {key}: primary.value pred={px['primary']['value']} gold={gx['primary']['value']}")
            if px["primary"]["status"] == gx["primary"]["status"]:
                prim_status_ok += 1
            else:
                metric_mismatches.append(f"{cid} {key}: primary.status pred={px['primary']['status']} gold={gx['primary']['status']}")
            if _num_close(px["secondary"]["value"], gx["secondary"]["value"], 0.01):
                sec_val_ok += 1
            else:
                metric_mismatches.append(f"{cid} {key}: secondary.value pred={px['secondary']['value']} gold={gx['secondary']['value']}")
            if px["secondary"]["status"] == gx["secondary"]["status"]:
                sec_status_ok += 1
            else:
                metric_mismatches.append(f"{cid} {key}: secondary.status pred={px['secondary']['status']} gold={gx['secondary']['status']}")
            if px["secondary"]["meets_limit"] == gx["secondary"]["meets_limit"]:
                sec_meets_ok += 1
            else:
                metric_mismatches.append(f"{cid} {key}: meets_limit pred={px['secondary']['meets_limit']} gold={gx['secondary']['meets_limit']}")

        # 4. comparison ids
        g_cids = _comp_ids(g.get("comparisons_json", "[]"))
        p_cids = _comp_ids(p.get("comparisons_json", "[]"))
        if g_cids:
            comp_gold_total += 1
        if g_cids == p_cids:
            comp_exact_cases += 1

        # 5. evidence id precision & recall
        g_eids = _evidence_ids(g.get("evidence_refs_json", "[]"))
        p_eids = _evidence_ids(p.get("evidence_refs_json", "[]"))
        if not g_eids and not p_eids:
            ev_prec_sum += 1.0
            ev_rec_sum += 1.0
        else:
            inter = len(g_eids & p_eids)
            ev_prec_sum += (inter / len(p_eids)) if p_eids else 0.0
            ev_rec_sum += (inter / len(g_eids)) if g_eids else 0.0

    return {
        "n_cases": n,
        "allocations_exact": alloc_exact,
        "allocations_misses": alloc_misses,
        "unallocated_exact": unalloc_exact,
        "unallocated_misses": unalloc_misses,
        "metrics_pair_total": pair_total,
        "metrics_pair_present": pair_present,
        "primary_value_within_0.01": prim_val_ok,
        "primary_status_exact": prim_status_ok,
        "secondary_value_within_0.01": sec_val_ok,
        "secondary_status_exact": sec_status_ok,
        "secondary_meets_limit_exact": sec_meets_ok,
        "metric_mismatches": metric_mismatches,
        "comparison_ids_exact_cases": comp_exact_cases,
        "comparison_gold_nonempty_cases": comp_gold_total,
        "evidence_precision_macro": round(ev_prec_sum / n, 4) if n else 0.0,
        "evidence_recall_macro": round(ev_rec_sum / n, 4) if n else 0.0,
    }


def _build_core_preds(
    dataset_dir: Path,
    *,
    use_interpreter: bool = False,
    model: str | None = None,
    batch_size: int = 5,
) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    from agent.interpreter import interpret_batch

    ds = load_dataset(dataset_dir)
    reqs = read_csv_rows(dataset_dir / "sample_marketing_requests.csv")
    preds: dict[str, dict[str, str]] = {}
    token_rows: list[dict[str, Any]] = []

    constraints_map: dict[str, Any] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    if use_interpreter:
        constraints_map, meta_map = interpret_batch(
            ds,
            reqs,
            batch_size=batch_size,
            model=model,
        )

    for r in reqs:
        cid = r["case_id"]
        per_ad_val: dict[str, float] | None = None
        incentive_override: float | None = None
        min_outcomes = 0

        if use_interpreter and cid in constraints_map:
            constraints = constraints_map[cid]
            meta = meta_map.get(cid, {})
            token_rows.append({
                "case_id": cid,
                "model": meta.get("model", ""),
                "stage": meta.get("stage", ""),
                "input_tokens": meta.get("input_tokens", 0),
                "output_tokens": meta.get("output_tokens", 0),
                "total_tokens": meta.get("total_tokens", 0),
            })
            vis_terms = {
                t.ad_id: t.value_usd
                for t in constraints.per_ad_value_terms
                if t.is_visible_at_as_of
            }
            if vis_terms and not r.get("outcome_value_usd", "").strip():
                per_ad_val = vis_terms
            if constraints.incentive_cost_usd is not None and not r.get("incentive_cost_usd", "").strip():
                incentive_override = constraints.incentive_cost_usd.value_usd
            if constraints.min_confirmed_outcomes is not None:
                min_outcomes = constraints.min_confirmed_outcomes.count

        plan = allocate_case(
            ds,
            r,
            per_ad_value_usd=per_ad_val,
            incentive_cost_override=incentive_override,
            min_confirmed_outcomes=min_outcomes,
        )
        preds[cid] = {
            "case_id": cid,
            "allocations_json": json.dumps(to_allocations_json(plan), separators=(",", ":")),
            "unallocated_budget_usd": str(plan.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(to_decision_metrics_json(plan.metrics), separators=(",", ":")),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps(build_evidence_refs(ds, r, plan), separators=(",", ":")),
            "rationale": "",
        }
    return preds, token_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--pred", default=None, help="Optional CSV path; omit to evaluate code/core directly.")
    ap.add_argument("--use-interpreter", action="store_true", help="Run LLM interpreter before allocator.")
    ap.add_argument("--model", default=None, help="Optional Gemini model override.")
    args = ap.parse_args()

    dataset_dir = Path(args.dataset)
    gold_rows = {r["case_id"]: r for r in read_csv_rows(dataset_dir / "sample_output.csv")}
    token_rows: list[dict[str, Any]] = []
    if args.pred:
        pred_rows = {r["case_id"]: r for r in read_csv_rows(Path(args.pred))}
        mode = f"CSV ({args.pred})"
    else:
        pred_rows, token_rows = _build_core_preds(
            dataset_dir,
            use_interpreter=args.use_interpreter,
            model=args.model,
        )
        mode = "code/core + interpreter" if args.use_interpreter else "code/core direct (deterministic only)"

    res = score(pred_rows, gold_rows)
    n = res["n_cases"]
    pt = res["metrics_pair_total"]
    print(f"=== Sample Score: {mode} (n={n}) ===")
    print(f"allocations_json exact:          {res['allocations_exact']}/{n}  misses={res['allocations_misses']}")
    print(f"unallocated_budget_usd exact:    {res['unallocated_exact']}/{n}  misses={res['unallocated_misses']}")
    print(f"decision_metrics pair coverage:  {res['metrics_pair_present']}/{pt}")
    print(f"  primary.value within 0.01:     {res['primary_value_within_0.01']}/{pt}")
    print(f"  primary.status exact:          {res['primary_status_exact']}/{pt}")
    print(f"  secondary.value within 0.01:   {res['secondary_value_within_0.01']}/{pt}")
    print(f"  secondary.status exact:        {res['secondary_status_exact']}/{pt}")
    print(f"  secondary.meets_limit exact:   {res['secondary_meets_limit_exact']}/{pt}")
    print(f"comparisons_json IDs exact:      {res['comparison_ids_exact_cases']}/{n} (gold non-empty cases: {res['comparison_gold_nonempty_cases']})")
    print(f"evidence_refs_json precision:    {res['evidence_precision_macro']:.4f}")
    print(f"evidence_refs_json recall:       {res['evidence_recall_macro']:.4f}")
    if token_rows:
        tot_in = sum(t["input_tokens"] for t in token_rows)
        tot_out = sum(t["output_tokens"] for t in token_rows)
        tot_all = sum(t["total_tokens"] for t in token_rows)
        print(f"\n=== Interpreter Token Usage per Case (n={len(token_rows)}) ===")
        for t in token_rows:
            print(f"  {t['case_id']:>8}  in={t['input_tokens']:>5}  out={t['output_tokens']:>4}  total={t['total_tokens']:>5}  model={t['model']}")
        print(f"  TOTAL     in={tot_in:>5}  out={tot_out:>4}  total={tot_all:>5}  avg_total={tot_all / len(token_rows):.1f}")
    if res["metric_mismatches"]:
        print("First 10 metric mismatches:")
        for mm in res["metric_mismatches"][:10]:
            print(f"  - {mm}")


if __name__ == "__main__":
    main()

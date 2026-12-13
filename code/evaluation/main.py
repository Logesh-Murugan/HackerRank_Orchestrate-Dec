"""Independent deterministic evaluator for generated output.csv.

Recomputes all metrics, caps, eligibility, cutoff compliance, and cited IDs
directly from raw dataset/ SQLite and CSV files WITHOUT importing code/core or code/agent.
Makes zero live LLM calls.

Usage:
    python code/evaluation/main.py --dataset dataset --requests dataset/marketing_requests.csv --csv output.csv --out code/evaluation/evaluation.md
    python code/evaluation/main.py --dataset dataset --requests dataset/sample_marketing_requests.csv --csv code/cache/sample_pred.csv --out code/evaluation/sample_evaluation.md
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

EPS = 1e-9


def _read_sqlite(dataset_dir: Path, name: str) -> list[dict[str, Any]]:
    db_path = dataset_dir / f"{name}.sqlite"
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(f'SELECT * FROM "{name}"')]
    finally:
        con.close()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


class RawData:
    """Self-contained read-only view of dataset/."""

    def __init__(self, dataset_dir: Path) -> None:
        self.scopes = _read_sqlite(dataset_dir, "case_scopes")
        self.ads = _read_sqlite(dataset_dir, "ads")
        self.ad_limits = _read_sqlite(dataset_dir, "ad_limits")
        self.deliveries = _read_sqlite(dataset_dir, "delivery_report")
        self.outcomes = _read_sqlite(dataset_dir, "outcome_reports")
        self.secondary = _read_sqlite(dataset_dir, "secondary_reports")
        self.ab_tests = _read_sqlite(dataset_dir, "ab_tests")
        self.video_segs = _read_sqlite(dataset_dir, "video_segment_metrics")

        self.scopes_by_case: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        self.scope_by_id: dict[str, dict[str, Any]] = {}
        for s in self.scopes:
            self.scope_by_id[s["scope_id"]] = s
            if s.get("case_id") is not None:
                self.scopes_by_case[s["case_id"]].append(s)

        self.ad_ids = {a["ad_id"] for a in self.ads}
        self.deliv_by_scope: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        self.deliv_by_id: dict[str, dict[str, Any]] = {}
        for d in self.deliveries:
            self.deliv_by_id[d["delivery_id"]] = d
            self.deliv_by_scope[d["scope_id"]].append(d)

        self.out_by_deliv_ev: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        self.out_by_id: dict[str, dict[str, Any]] = {}
        for o in self.outcomes:
            self.out_by_id[o["report_id"]] = o
            self.out_by_deliv_ev[(o["delivery_id"], o["event"])].append(o)

        self.sec_by_deliv_m: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        self.sec_by_id: dict[str, dict[str, Any]] = {}
        for sr in self.secondary:
            self.sec_by_id[sr["report_id"]] = sr
            self.sec_by_deliv_m[(sr["delivery_id"], sr["metric"])].append(sr)

        self.limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        self.limit_by_id: dict[str, dict[str, Any]] = {}
        for lim in self.ad_limits:
            self.limit_by_id[lim["limit_id"]] = lim
            self.limits_by_scope_ad[(lim["scope_id"], lim["ad_id"])].append(lim)

        self.ab_by_comp: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for ab in self.ab_tests:
            self.ab_by_comp[ab["comparison_id"]].append(ab)

        self.seg_by_id = {s["segment_report_id"]: s for s in self.video_segs}

    def source_visible(self, source_id: str, as_of: str, case_id: str) -> bool:
        if source_id == case_id or source_id.startswith("case_") or source_id == "campaign_brief":
            return True
        if source_id in self.scope_by_id or source_id in self.ad_ids:
            return True
        if source_id in self.deliv_by_id:
            return self.deliv_by_id[source_id]["delivery_date"] <= as_of
        if source_id in self.out_by_id:
            return self.out_by_id[source_id]["reported_on"] <= as_of
        if source_id in self.sec_by_id:
            return self.sec_by_id[source_id]["reported_on"] <= as_of
        if source_id in self.limit_by_id:
            return self.limit_by_id[source_id]["reported_on"] <= as_of
        if source_id in self.ab_by_comp:
            return any(r["reported_on"] <= as_of for r in self.ab_by_comp[source_id])
        if source_id in self.seg_by_id:
            return self.seg_by_id[source_id]["reported_on"] <= as_of
        return False

    def current_limit(self, scope_id: str, ad_id: str, as_of: str) -> dict[str, Any] | None:
        rows = [
            lim for lim in self.limits_by_scope_ad.get((scope_id, ad_id), [])
            if lim["reported_on"] <= as_of and lim["effective_on"] <= as_of
        ]
        if not rows:
            return None
        return max(rows, key=lambda x: (x["effective_on"], x["reported_on"], x.get("limit_id", "")))

    def recompute_pair_metrics(self, req: dict[str, str]) -> dict[tuple[str, str], dict[str, Any]]:
        as_of = req["as_of"]
        ev = req["success_event"]
        sec_m = req["secondary_metric"]
        sec_op = req["secondary_operator"]
        sec_lim = float(req["secondary_limit_pct"])
        obj = req["objective"]

        out: dict[tuple[str, str], dict[str, Any]] = {}
        for s in self.scopes_by_case.get(req["case_id"], []):
            if s.get("eligible") != 1:
                continue
            sid = s["scope_id"]
            by_ad: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for d in self.deliv_by_scope.get(sid, []):
                if d["delivery_date"] <= as_of:
                    by_ad[d["ad_id"]].append(d)
            for ad_id, delivs in by_ad.items():
                spend = sum(float(d["spend_usd"]) for d in delivs)
                o_cnt = 0
                o_pend = o_miss = False
                s_num = s_den = 0
                s_pend = s_miss = False
                for d in delivs:
                    did = d["delivery_id"]
                    o_rows = [o for o in self.out_by_deliv_ev.get((did, ev), []) if o["reported_on"] <= as_of]
                    o_lat = max(o_rows, key=lambda r: r["reported_on"]) if o_rows else None
                    if o_lat is None:
                        o_miss = True
                    elif o_lat["count"] is None:
                        o_pend = True
                    else:
                        o_cnt += int(o_lat["count"])

                    sr_rows = [sr for sr in self.sec_by_deliv_m.get((did, sec_m), []) if sr["reported_on"] <= as_of]
                    sr_lat = max(sr_rows, key=lambda r: r["reported_on"]) if sr_rows else None
                    if sr_lat is None:
                        s_miss = True
                    elif sr_lat["numerator"] is None or sr_lat["denominator"] is None:
                        s_pend = True
                    else:
                        s_num += int(sr_lat["numerator"])
                        s_den += int(sr_lat["denominator"])

                out_status = "pending" if o_pend else ("unavailable" if o_miss else "confirmed")
                sec_status = "pending" if s_pend else ("unavailable" if (s_miss or s_den == 0) else "confirmed")
                sec_val = round(100.0 * s_num / s_den, 2) if sec_status == "confirmed" else None
                if sec_val is None:
                    meets = None
                elif sec_op == "<=":
                    meets = (100.0 * s_num / s_den) <= sec_lim + EPS
                else:
                    meets = (100.0 * s_num / s_den) >= sec_lim - EPS

                cpo = (spend / o_cnt) if (out_status == "confirmed" and o_cnt > 0) else None
                if obj == "cost_per_outcome":
                    prim_status = "unavailable" if (out_status == "confirmed" and o_cnt == 0) else out_status
                    prim_val = round(cpo, 2) if cpo is not None else None
                elif obj == "max_confirmed_outcomes":
                    prim_status = out_status
                    prim_val = o_cnt if out_status == "confirmed" else None
                else:
                    prim_status = out_status
                    prim_val = None  # net_value may use per-ad text terms

                out[(ad_id, sid)] = {
                    "spend_usd": round(spend, 2),
                    "outcomes": o_cnt if out_status == "confirmed" else None,
                    "cpo": cpo,
                    "primary_status": prim_status,
                    "primary_value": prim_val,
                    "secondary_status": sec_status,
                    "secondary_value": sec_val,
                    "meets_limit": meets,
                }
        return out


def evaluate_case(raw: RawData, req: dict[str, str], row: dict[str, str] | None) -> tuple[str, list[str]]:
    cid = req["case_id"]
    if row is None:
        return "FAIL", ["missing row in output CSV"]

    errs: list[str] = []
    as_of = req["as_of"]
    budget = float(req["budget_usd"])

    # 1. JSON format checks
    parsed: dict[str, list[dict[str, Any]]] = {}
    for col in JSON_COLS:
        cell = row.get(col, "")
        if "\n" in cell or "\r" in cell:
            errs.append(f"{col}: contains newline")
        try:
            obj = json.loads(cell)
            if not isinstance(obj, list) or not all(isinstance(x, dict) for x in obj):
                errs.append(f"{col}: not a JSON array of objects")
            else:
                parsed[col] = obj
        except json.JSONDecodeError as e:
            errs.append(f"{col}: invalid JSON ({e})")

    # 2. Budget reconciliation
    allocs = parsed.get("allocations_json", [])
    try:
        unalloc = float(row.get("unallocated_budget_usd", "0"))
    except ValueError:
        errs.append("unallocated_budget_usd not numeric")
        unalloc = 0.0
    total_alloc = sum(float(a.get("allocation_usd", 0)) for a in allocs)
    if abs((total_alloc + unalloc) - budget) > 0.02:
        errs.append(f"budget mismatch: {total_alloc} + {unalloc} != {budget}")

    # 3. Recompute metrics independently & verify decision_metrics_json
    expected_pairs = raw.recompute_pair_metrics(req)
    dm_list = parsed.get("decision_metrics_json", [])
    dm_map = {
        (m.get("ad_variant_id"), (m.get("scope") or {}).get("scope_id")): m
        for m in dm_list
    }
    for key, exp in expected_pairs.items():
        got = dm_map.get(key)
        if got is None:
            errs.append(f"decision_metrics missing {key}")
            continue
        if got["primary"]["status"] != exp["primary_status"]:
            errs.append(f"{key} primary.status={got['primary']['status']} != {exp['primary_status']}")
        if exp["primary_value"] is not None:
            gv = got["primary"]["value"]
            if gv is None or abs(float(gv) - float(exp["primary_value"])) > 0.02:
                errs.append(f"{key} primary.value={gv} != {exp['primary_value']}")
        if got["secondary"]["status"] != exp["secondary_status"]:
            errs.append(f"{key} secondary.status={got['secondary']['status']} != {exp['secondary_status']}")
        if exp["secondary_value"] is not None:
            sv = got["secondary"]["value"]
            if sv is None or abs(float(sv) - float(exp["secondary_value"])) > 0.02:
                errs.append(f"{key} secondary.value={sv} != {exp['secondary_value']}")
        if got["secondary"]["meets_limit"] != exp["meets_limit"]:
            errs.append(f"{key} meets_limit={got['secondary']['meets_limit']} != {exp['meets_limit']}")

    # 4. Eligibility, caps, secondary limit, pending never funded
    eligible_scopes = {
        s["scope_id"]: s
        for s in raw.scopes_by_case.get(cid, [])
        if s.get("eligible") == 1
    }
    scope_used: dict[str, float] = collections.Counter()
    for a in allocs:
        aid = a.get("ad_variant_id", "")
        sid = (a.get("scope") or {}).get("scope_id", "")
        amt = float(a.get("allocation_usd", 0))
        if amt <= 0:
            errs.append(f"non-positive allocation {amt} for {aid}@{sid}")
        if sid not in eligible_scopes:
            errs.append(f"ineligible scope funded: {sid}")
            continue
        scope_used[sid] += amt
        exp = expected_pairs.get((aid, sid))
        if exp is None:
            errs.append(f"funded pair without delivery evidence: {aid}@{sid}")
        else:
            if exp["primary_status"] != "confirmed" or exp["secondary_status"] != "confirmed":
                errs.append(f"funded non-confirmed/pending pair: {aid}@{sid}")
            if exp["meets_limit"] is not True:
                errs.append(f"funded secondary-failing pair: {aid}@{sid}")
        lim = raw.current_limit(sid, aid, as_of)
        if lim is not None:
            if lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 0.02:
                errs.append(f"{aid}@{sid} alloc {amt} > active max_spend_usd {lim['max_spend_usd']}")
            if lim.get("remaining_capacity") is not None and exp and exp["cpo"]:
                cap_amt = math.floor(int(lim["remaining_capacity"]) * exp["cpo"] + EPS)
                if amt > cap_amt + 0.02:
                    errs.append(f"{aid}@{sid} alloc {amt} > capacity cap {cap_amt}")

    for sid, used in scope_used.items():
        scap = eligible_scopes[sid].get("max_spend_usd")
        if scap is not None and used > float(scap) + 0.02:
            errs.append(f"scope {sid} spend {used} > scope cap {scap}")

    # 5. Evidence cutoff check & rationale
    for ev in parsed.get("evidence_refs_json", []):
        src = str(ev.get("source_id", "")).strip()
        if not src or not raw.source_visible(src, as_of, cid):
            errs.append(f"cited source_id missing or after as_of ({as_of}): {src}")

    if not str(row.get("rationale", "")).strip():
        errs.append("empty rationale")

    return ("PASS" if not errs else "FAIL"), errs


def run_evaluation(dataset_dir: Path, requests_path: Path, csv_path: Path, out_md: Path) -> tuple[int, int]:
    raw = RawData(dataset_dir)
    _, reqs = _read_csv(requests_path)
    header, pred_rows = _read_csv(csv_path)
    pred_by_cid = {r["case_id"]: r for r in pred_rows}

    header_ok = header == EXPECTED_HEADER
    count_ok = len(pred_rows) == len(reqs)

    verdicts: list[tuple[str, str, list[str]]] = []
    passed = 0
    for req in reqs:
        cid = req["case_id"]
        status, errs = evaluate_case(raw, req, pred_by_cid.get(cid))
        if status == "PASS":
            passed += 1
        verdicts.append((cid, status, errs))

    total = len(reqs)
    failed = total - passed
    lines = [
        "# Evaluation Report",
        "",
        f"- **Scored CSV:** `{csv_path}`",
        f"- **Requests:** `{requests_path}` ({total} cases)",
        f"- **Header Exact Match:** `{header_ok}`",
        f"- **Row Count Match:** `{count_ok}` ({len(pred_rows)}/{total})",
        f"- **Passed:** **{passed}/{total}**",
        f"- **Failed:** **{failed}/{total}**",
        "",
        "Checks performed per case (independently from raw SQLite/CSV without importing agent/allocator):",
        "1. Compact single-line JSON arrays & schema types",
        "2. Budget reconciliation (`allocated + unallocated == budget_usd`)",
        "3. `decision_metrics_json` completeness, `as_of` cutoff, primary/secondary values (±0.02), status, and `meets_limit`",
        "4. Scope eligibility (`eligible == 1`), scope caps, newest valid `ad_limits` (`effective_on <= as_of`, `reported_on <= as_of`), and pending/failing never funded",
        "5. Cited `evidence_refs_json` `source_id` existence and `as_of` visibility + non-empty `rationale`",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Verdict | Reason / Details |",
        "| --- | --- | --- |",
    ]
    for cid, status, errs in verdicts:
        reason = "All checks passed." if not errs else "; ".join(errs).replace("|", "/")
        lines.append(f"| `{cid}` | **{status}** | {reason} |")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return passed, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--requests", default="dataset/marketing_requests.csv")
    ap.add_argument("--csv", default="output.csv")
    ap.add_argument("--out", default="code/evaluation/evaluation.md")
    args = ap.parse_args()

    passed, total = run_evaluation(
        Path(args.dataset),
        Path(args.requests),
        Path(args.csv),
        Path(args.out),
    )
    print(f"Evaluation complete: {passed}/{total} PASS -> {args.out}")


if __name__ == "__main__":
    main()

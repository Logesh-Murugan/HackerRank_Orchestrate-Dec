"""Baseline allocator, inferred from the 37 public sample plans.

Usage (from the repo root):  python3 reference_solver.py [dataset_dir]
Prints how many sample allocations it reproduces exactly.
It reads no case IDs or answers as rules; sample_output.csv is used only to score.

NOT covered (your agent must add these): terms stated in the question text,
reservation-price requests, test fees and dates, placement-approval text that
restricts which creative may run, peer benchmarks, forecasts.
"""
import collections, csv, json, math, sqlite3, sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "dataset")

def table(name):
    con = sqlite3.connect(f"file:{D / (name + '.sqlite')}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(f"select * from {name}")]

SCOPES = table("case_scopes")
LIMITS = table("ad_limits")
DELIVERIES = table("delivery_report")
OUTCOMES = table("outcome_reports")
SECONDARY = table("secondary_reports")

def latest(rows, cutoff):
    seen = [r for r in rows if r["reported_on"] <= cutoff]
    return max(seen, key=lambda r: r["reported_on"]) if seen else None

def evidence(r, scope_id):
    """(spend, outcomes, rate%) per ad, using only data visible at as_of."""
    by_ad = collections.defaultdict(list)
    for d in DELIVERIES:
        if d["scope_id"] == scope_id and d["delivery_date"] <= r["as_of"]:
            by_ad[d["ad_id"]].append(d)
    for ad, deliveries in by_ad.items():
        spend = count = num = den = 0
        settled = True
        for d in deliveries:
            o = latest([x for x in OUTCOMES if x["delivery_id"] == d["delivery_id"]
                        and x["event"] == r["success_event"]], r["as_of"])
            s = latest([x for x in SECONDARY if x["delivery_id"] == d["delivery_id"]
                        and x["metric"] == r["secondary_metric"]], r["as_of"])
            if not o or not s or o["count"] is None or s["numerator"] is None:
                settled = False
                break
            spend += d["spend_usd"]; count += o["count"]
            num += s["numerator"]; den += s["denominator"]
        if settled and count and den and spend:
            yield ad, spend, count, 100 * num / den

def current_limit(scope_id, ad, cutoff):
    """The newest limit that is both published and in force. Older ones are superseded."""
    rows = [x for x in LIMITS if x["scope_id"] == scope_id and x["ad_id"] == ad
            and x["reported_on"] <= cutoff and x["effective_on"] <= cutoff]
    return max(rows, key=lambda x: (x["effective_on"], x["reported_on"])) if rows else None

def solve(r):
    limit_pct = float(r["secondary_limit_pct"])
    caps, candidates = {}, []
    for s in SCOPES:
        if s["case_id"] != r["case_id"] or not s["eligible"]:
            continue
        caps[s["scope_id"]] = s["max_spend_usd"] if s["max_spend_usd"] is not None else math.inf
        for ad, spend, count, rate in evidence(r, s["scope_id"]):
            ok = (rate <= limit_pct + 1e-9 if r["secondary_operator"] == "<="
                  else rate >= limit_pct - 1e-9)
            if not ok:
                continue
            cost = spend / count
            if r["objective"] == "net_value":
                value = float(r["outcome_value_usd"] or 0) - float(r["incentive_cost_usd"] or 0)
                score = value / cost - 1
                if score <= 0:
                    continue
            else:
                score = 1 / cost
            lim = current_limit(s["scope_id"], ad, r["as_of"])
            ad_cap = math.inf
            if lim:
                if lim["max_spend_usd"] is not None:
                    ad_cap = lim["max_spend_usd"]
                if lim["remaining_capacity"] is not None:
                    ad_cap = min(ad_cap, math.floor(lim["remaining_capacity"] * cost + 1e-9))
            candidates.append((score, ad, s["scope_id"], ad_cap))
    left, used, plan = float(r["budget_usd"]), collections.Counter(), {}
    for score, ad, sid, ad_cap in sorted(candidates, reverse=True):
        amount = min(left, ad_cap, caps[sid] - used[sid])
        if amount > 0:
            plan[(ad, sid)] = amount
            left -= amount
            used[sid] += amount
    return plan, left

if __name__ == "__main__":
    reqs = {r["case_id"]: r for r in csv.DictReader(open(D / "sample_marketing_requests.csv"))}
    gold = {r["case_id"]: r for r in csv.DictReader(open(D / "sample_output.csv"))}
    misses = []
    for cid, r in reqs.items():
        want = {(x["ad_variant_id"], x["scope"]["scope_id"]): float(x["allocation_usd"])
                for x in json.loads(gold[cid]["allocations_json"])}
        if solve(r)[0] != want:
            misses.append(cid)
    print(f"{len(reqs) - len(misses)}/{len(reqs)} sample allocations reproduced; misses: {misses}")

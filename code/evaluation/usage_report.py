"""Generate code/evaluation/usage_report.md from real JSONL token logs.

Usage:
    python code/evaluation/usage_report.py --log code/logs/token_usage.jsonl --out code/evaluation/usage_report.md --requests 500
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
from typing import Any

# Reference list-price estimates per 1M tokens (USD) — clearly marked as estimates only.
# Actual spend on Google AI Studio Free Tier is $0.00.
EST_PRICE_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
    "gemini-3.8-flash": (0.30, 2.50),
    "gemini-3.6-flash": (0.30, 2.50),
    "gemini-3-flash-preview": (0.30, 2.50),
    "gemini-4-hydrogen": (0.50, 3.00),
}


def _count_trace_sources(traces_dir: Path, requests_csv: Path) -> tuple[int, int, int]:
    """Return (total_scored_traces, cached_model_text_count, offline_ledger_text_count)."""
    if not traces_dir.exists() or not requests_csv.exists():
        return 0, 0, 0
    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        scored_ids = [r["case_id"] for r in csv.DictReader(f)]
    cached_txt = offline_txt = total = 0
    for cid in scored_ids:
        tp = traces_dir / f"{cid}.json"
        if not tp.exists():
            continue
        total += 1
        data = json.loads(tp.read_text(encoding="utf-8"))
        if data.get("offline_ledger_text"):
            offline_txt += 1
        else:
            cached_txt += 1
    return total, cached_txt, offline_txt


def build_usage_report(
    log_path: Path,
    out_md: Path,
    num_requests: int,
    traces_dir: Path = Path("code/traces"),
    requests_csv: Path = Path("dataset/marketing_requests.csv"),
) -> dict[str, Any]:
    rows = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))

    by_model: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"live_calls": 0, "cache_hits": 0, "input": 0, "output": 0, "thinking": 0, "total": 0}
    )

    for r in rows:
        m = str(r.get("model") or "unknown")
        st = by_model[m]
        if r.get("cached"):
            st["cache_hits"] += 1
            continue
        st["live_calls"] += 1
        inp = int(r.get("input_tokens") or 0)
        out = int(r.get("output_tokens") or 0)
        tot = int(r.get("total_tokens") or (inp + out))
        think = max(0, tot - inp - out)
        st["input"] += inp
        st["output"] += out
        st["thinking"] += think
        st["total"] += tot

    tot_calls = sum(v["live_calls"] for v in by_model.values())
    tot_hits = sum(v["cache_hits"] for v in by_model.values())
    tot_in = sum(v["input"] for v in by_model.values())
    tot_out = sum(v["output"] for v in by_model.values())
    tot_think = sum(v["thinking"] for v in by_model.values())
    tot_all = sum(v["total"] for v in by_model.values())

    est_total_usd = 0.0
    tr_total, tr_cached, tr_offline = _count_trace_sources(traces_dir, requests_csv)
    lines = [
        "# Token Usage and Cost Report",
        "",
        f"- **Token Log:** `{log_path}`",
        f"- **Requests in Run:** {num_requests}",
        f"- **Actual API Cost:** **$0.00** (Google AI Studio Free Tier)",
        f"- **Scored Trace Text Source (`{traces_dir}`):** {tr_cached}/{tr_total} rows used model-generated/cached planner text; {tr_offline}/{tr_total} rows used deterministic `offline_ledger_text`.",
        "",
        "> **Note:** List-price costs below are **estimates** calculated from reference per-1M-token rates (`input` / `output + thinking`) for budgeting comparison only; actual billed cost was **$0.00**.",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Live Calls | Cache Hits | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Est. List-Price Cost (USD, estimate) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for m, st in sorted(by_model.items()):
        in_rate, out_rate = EST_PRICE_PER_1M.get(m, (0.10, 0.40))
        est = (st["input"] / 1_000_000.0) * in_rate + ((st["output"] + st["thinking"]) / 1_000_000.0) * out_rate
        est_total_usd += est
        lines.append(
            f"| Google Gemini | `{m}` | {st['live_calls']:,} | {st['cache_hits']:,} | "
            f"{st['input']:,} | {st['output']:,} | {st['thinking']:,} | {st['total']:,} | ${est:.4f} |"
        )

    lines.extend([
        f"| **TOTAL** | **All Models** | **{tot_calls:,}** | **{tot_hits:,}** | "
        f"**{tot_in:,}** | **{tot_out:,}** | **{tot_think:,}** | **{tot_all:,}** | **${est_total_usd:.4f}** |",
        "",
        "## Per-Request Averages",
        "",
        f"- **Average total tokens / request:** {tot_all / max(1, num_requests):,.1f}",
        f"- **Average input tokens / request:** {tot_in / max(1, num_requests):,.1f}",
        f"- **Average output tokens / request:** {tot_out / max(1, num_requests):,.1f}",
        f"- **Actual cost / request:** $0.0000 (Free Tier)",
        f"- **Estimated list-price cost / request (estimate):** ${est_total_usd / max(1, num_requests):.6f}",
        "",
    ])

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return {
        "live_calls": tot_calls,
        "cache_hits": tot_hits,
        "total_tokens": tot_all,
        "est_total_usd": round(est_total_usd, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="code/logs/token_usage.jsonl")
    ap.add_argument("--out", default="code/evaluation/usage_report.md")
    ap.add_argument("--requests", type=int, default=500)
    args = ap.parse_args()

    res = build_usage_report(Path(args.log), Path(args.out), args.requests)
    print(f"Usage report written to {args.out}: {res}")


if __name__ == "__main__":
    main()

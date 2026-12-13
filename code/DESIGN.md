# Campaign Budget Allocation Agent — Design (`code/DESIGN.md`)

**Core principle:** The LLM decides what the question, policy text, and creative assets mean; deterministic Python code performs all filtering by `as_of`, metric arithmetic, limit checks, reservation math, and budget allocation. No IDs (`case_id`, `ad_id`, `scope_id`) or per-question answers are hardcoded. All text I/O uses `encoding="utf-8"` (CSV reads also use `newline=""`); `output.csv` is written in UTF-8 with LF line endings.

---

## 1. Data Model & Join Keys

All 8 SQLite databases under `dataset/` are opened read-only. Briefs live in `dataset/campaign_briefs/*.md` (30 files, mapped by `campaign_id`). Creative assets live in `dataset/media/` (88 files, 22.33 MB: 60 `.jpg`, 28 `.mp4`).

| Source | Rows | PK / Key | Join Keys & Purpose |
| --- | ---: | --- | --- |
| `marketing_requests.csv` / `sample_*.csv` | 500 / 37 | `case_id` | `campaign_id`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `success_event`, `outcome_value_usd`, `incentive_cost_usd`, `secondary_metric`, `secondary_operator`, `secondary_limit_pct`, `question` |
| `campaign_briefs/*.md` | 30 | `campaign_id` | Shared campaign goal, qualifying outcome, total budget, testing allowance, deadline rules |
| `case_scopes.sqlite` | 1,239 | `scope_id` | `case_id` (45 rows `NULL` = peer scopes), `eligible` (726 yes / 468 no), `max_spend_usd`, geo/audience/platform/channel/device/os/language/age_band |
| `ads.sqlite` | 221 | `ad_id` | `campaign_id`, `ad_source` (`campaign`=207, `peer`=14), `brand`, `ad_copy`, `cta`, `media_path` (121 `.jpg`, 92 `.mp4`, 8 empty) |
| `ad_limits.sqlite` | 792 | `limit_id` | `(scope_id, ad_id)`, `max_spend_usd`, `remaining_capacity`, `effective_on`, `reported_on`, `reason` (prose holds quotes, approvals, crop/market restrictions) |
| `delivery_report.sqlite` | 2,155 | `delivery_id` | `(scope_id, ad_id)`, `delivery_date`, `impressions`, `clicks`, `interactions`, `video_starts`, `spend_usd` |
| `outcome_reports.sqlite` | 4,571 | `report_id` | `(delivery_id, event, reported_on)`, `stage` (`funnel`=2,289, `outcome`=2,282), `count` (62 `NULL` pending), `settles_on`, `measurement_definition` (166 distinct) |
| `secondary_reports.sqlite` | 2,193 | `report_id` | `(delivery_id, metric, reported_on)`, `numerator` (77 `NULL` pending), `denominator` (0 zero-den rows), `window_days`, `settles_on` |
| `ab_tests.sqlite` | 210 | `(comparison_id, arm_id, delivery_id)` | 98 distinct `comparison_id`, 210 deliveries; `assignment_method`, `changed_element`, `held_fixed`, `reported_on` |
| `video_segment_metrics.sqlite` | 594 | `segment_report_id` | `delivery_id` (270 distinct), `segment_start_ms`, `segment_end_ms`, `playbacks_at_start`, `playbacks_at_end`, `cta_clicks`, `reported_on` |

**Join path:** `request.case_id` → `case_scopes.scope_id` (and `request.campaign_id` → `campaign_briefs` + `ads`) → `delivery_report.delivery_id` → `outcome_reports` / `secondary_reports` / `ab_tests` / `video_segment_metrics`. `ad_limits` joins on `(scope_id, ad_id)`.
**Cutoff rule (`as_of`):** Keep only `delivery_date <= as_of`, `reported_on <= as_of`, and for `ad_limits` both `reported_on <= as_of` and `effective_on <= as_of`. Outcomes/secondary metrics take the latest snapshot with `reported_on <= as_of`; if `count` or `numerator` is `NULL`, status is `pending` (never `0`).

---

## 2. Scored Question Families (n = 500, multi-label)

| Family | Scored (500) | Sample (37) | Sample Gap? | Key Pattern / Risk |
| --- | ---: | ---: | :---: | --- |
| `cost_per_outcome` objective | 418 | 34 | No | Minimize spend / qualifying outcome within secondary limit |
| `net_value` (CSV values populated) | 36 | 2 | No | `outcome_value_usd` / `incentive_cost_usd` present in CSV |
| `net_value` (**empty CSV values**) | 16 | 0 | **YES** | Signed per-ad contribution published in question text |
| `max_confirmed_outcomes` objective | 30 | 1 | No | Maximize projected/confirmed qualifying outcomes |
| `secondary_operator = '>='` (share floor) | 10 | 4 | No | Audited share metrics (`>=` floor instead of `<=` cap) |
| Creative / copy / video / timestamp | 233 | 18 | No | Cite exact timestamp (`MM:SS`), image detail, or copy line |
| Money terms mentioned in text | 180 | 11 | No | Per-ad contribution, fees, quotes, caps in prose |
| Signed per-ad contribution terms | 16 | 0 | **YES** | e.g., `$22 per qualifying unit for ad_X and $25 for ad_Y` |
| Complete-block / reservation-price | 20 | 0 | **YES** | `no partial blocks` / `full-budget alternatives`; 10 `net_value` + 10 `max_confirmed_outcomes` |
| A/B test fees / arm costs in text | 14 | 2 | No | e.g., `$24 of media per arm` + fees; check `fits_budget` |
| A/B test dates / deadline / review window | 91 | 7 | No | Delivery + reporting lag vs review date; `fits_deadline` |
| Placement-approval restrictions | 58 | 5 | No | Prose requirements in question or `ad_limits.reason` (crop, wrong market, approved asset) |
| Peer benchmark (any mention) | 57 | 1 | No | Evaluate comparability of goal, audience, and window |
| Peer benchmark with named `delivery_XXXX` | 57 | 0 | **YES** | Question names an exact reference extract `delivery_XXXX` |
| Question names specific `ad_XX` IDs | 46 | 0 | **YES** | Per-ad overrides, exclusions, or contribution terms |
| "Decide what can go live today" | 32 | 1 | No | Operational go-live call + completed arms + next A/B test |
| Pending / late / partial report handling | 136 | 13 | No | Latest snapshot pending at `as_of`; never fundable |
| Forecast / projection / bounds | 51 | 3 | No | Whole-outcome floor rounding from historical rate × reservation |
| Propose future A/B test | 100 | 3 | No | Arms, `varied`, `held_fixed`, `decision_rule`, cost/timing |
| Completed A/B comparison cited | 16 | 2 | No | Must analyze both arms from `ab_tests.sqlite` |
| Language match (copy vs audience) | 6 | 0 | **YES** | Verify ad copy language matches `case_scopes.language` |

**Highest-risk zero-sample families:** (1) `net_value` with empty CSV values / signed per-ad terms (16), (2) complete-block / reservation-price bookings (20), (3) peer benchmarks naming `delivery_XXXX` (57), (4) named `ad_XX` references (46), and (5) language match checks (6).

---

## 3. Architecture & Execution Order

```text
request + as_of
   │
   ├─► (1) Basic Retrieval (as_of)   ──► campaign brief, eligible/all scopes, candidate ads,
   │                                     deliveries, outcomes, secondary, ad_limits (+ reason text),
   │                                     ab_tests, video_segments, referenced peer deliveries
   │
   ├─► (2) Multimodal Inspector      ──► Gemini vision/video pass, cached by (ad_id, media_path)
   │                                     (JSON: objects, overlays, language, market cues, timestamps)
   │
   ├─► (3) LLM Request Interpreter   ──► receives question + brief + candidate ads + ad_limits reasons;
   │       (max 1 call/case, cached)     emits strict Pydantic JSON of constraints & restrictions
   │
   ├─► (4) Deterministic Ledger      ──► ALL arithmetic, limit/approval enforcement, reservation math,
   │       & Allocator (code/allocator)  secondary check, spill rules, test cost/deadline math
   │
   ├─► (5) LLM Planner               ──► receives full tool output + immutable ledger in prompt;
   │       (max 1 call + ≤2 follow-up    writes creative_recommendations_json, comparisons_json,
   │        tool turns, cached)          evidence_refs_json, and rationale
   │
   ├─► (6) Verifier + 1 Repair Pass  ──► schema, budget sum, cutoff, source_id existence, limits;
   │       (at most 1 repair LLM call)   triggers 1 planner repair call only on failure
   │
   └─► (7) Traces & Token Logs       ──► code/traces/<case_id>.json + code/logs/token_usage.jsonl
                                         (every tool call, LLM call, cache hit, model, tokens, cost)

Separate Evaluator (code/evaluation/main.py):
   Recomputes metrics, caps, eligibility, cutoff compliance, and budget math directly from raw
   dataset/ SQLite files & CSVs — NEVER imports code/allocator.py. Writes evaluation/evaluation.md
   (one verdict per scored case_id) and evaluation/usage_report.md (from token_usage.jsonl).
```

### Explicit Allocator Rules (`code/allocator.py`)
1. **Newest valid limit wins:** Filter `ad_limits` to `reported_on <= as_of` and `effective_on <= as_of`. Select the single newest row ordered by `(effective_on, reported_on)` to replace older limits — **never** take the minimum across all historical rows.
2. **Pending is never fundable:** If the latest outcome or secondary snapshot at `as_of` has `count IS NULL` or `numerator IS NULL` (or missing report / zero denominator), mark status `pending` / `unavailable` and exclude from funding. No override allows funding pending results.
3. **Per-`(ad, scope)` secondary limit:** Evaluate the secondary metric and `<=` / `>=` threshold strictly per `(ad_id, scope_id)` — **never** pool rates across markets/scopes.
4. **Shared scope cap with spillover:** All ads in a scope share `case_scopes.max_spend_usd`. Allocate greedily by objective score; when an ad hits its own `ad_limit` (`min(max_spend_usd, floor(remaining_capacity * cost))`), spare room in that scope spills to the next-best passing ad.
5. **Unsupported money stays unallocated:** Remaining budget with no passing, eligible, settled, cap-available placement stays in `unallocated_budget_usd`. For complete-block/reservation requests, choose at most one full-budget block (or leave the full budget unallocated if none passes and yields positive net value).
6. **Full `decision_metrics_json` coverage:** Emit an entry for **every** eligible `(ad, scope)` pair that has delivery/report evidence — including failing and pending ones (`meets_limit`: `true`, `false`, or `null`).

### Call Budget, Caching & Observability
- **Per-case LLM budget:** ≤ 1 interpreter call + 1 planner call (+ ≤ 2 follow-up tool turns only if missing data is requested) + 1 repair call only when the verifier fails.
- **Caching & Resume:** Creative analysis is cached by `(ad_id, media_path)` in `code/cache/creatives.json`. Every interpreter, planner, and repair LLM call is keyed by input hash and cached in `code/cache/llm_calls/` so interrupted runs resume cleanly with zero duplicate API spend.
- **Tracing & Token Logging:** Each case writes `code/traces/<case_id>.json` recording retrieved tool inputs/outputs, LLM prompts/responses (secrets redacted), cache hits, and verifier results. Every live LLM call appends provider, model, stage, `case_id`, input/output tokens, and estimated USD cost to `code/logs/token_usage.jsonl`.

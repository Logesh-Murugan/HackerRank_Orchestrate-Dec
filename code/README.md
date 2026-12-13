# Marketing Budget Allocation Agent (`code/`)

## Setup

1. Python 3.11+ recommended. Install dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
2. Copy `code/.env.example` to `.env` at the repository root and set `GEMINI_API_KEY`.
   - `MODEL` defaults to `gemini-3.5-flash-lite` (fallback: `gemini-3.1-flash-lite`).

## Reproduce `output.csv` and Reports

Run from the repository root:

```bash
python code/main.py --dataset dataset --requests dataset/marketing_requests.csv --out output.csv
```

Run the independent evaluator and token usage report:

```bash
python code/evaluation/main.py --dataset dataset --requests dataset/marketing_requests.csv --csv output.csv --out code/evaluation/evaluation.md
python code/evaluation/usage_report.py --log code/logs/token_usage.jsonl --out code/evaluation/usage_report.md --requests 500
```

Run unit tests and sample scoring:

```bash
python -m unittest discover -s code/tests -v
python code/evaluation/score_samples.py --dataset dataset
```

## Architecture

1. **Basic Retrieval (`code/core/retrieval.py`):** Filters scopes (`eligible == 1`), deliveries (`delivery_date <= as_of`), latest outcome/secondary snapshots (`reported_on <= as_of`), newest valid `ad_limits` (`effective_on <= as_of` and `reported_on <= as_of`), completed `ab_tests`, and `video_segment_metrics`.
2. **Multimodal Creative Inspector (`code/agent/creative.py`):** Inspects each referenced `.jpg`/`.mp4` once via Gemini Flash Lite (cached in `code/cache/creatives.json`), extracting visible text, unit counts, framing, copy language, store/market names, CTA, and `mm:ss` scenes.
3. **Request Interpreter (`code/agent/interpreter.py`):** Batched (5 cases/call) structured extraction of question-text terms (per-ad signed values, reservation/block rules, A/B test fees/dates, placement restrictions, named peer deliveries).
4. **Deterministic Ledger & Allocator (`code/core/metrics.py`, `code/core/allocator.py`):** Performs all arithmetic, secondary limit checks per `(ad, scope)`, shared scope cap spillover, newest-valid `ad_limits` enforcement, all-or-nothing reservation block selection, and deterministic `evidence_refs_json` generation.
5. **Planner & Verifier (`code/agent/planner.py`, `code/agent/verifier.py`):** Batched (5 cases/call) grounded narrative/comparison/creative writer with immutable ledger inputs, followed by deterministic verification and at most 1 repair pass.

## How Comparisons & Evaluator Work

- **Comparisons:** Completed `ab_tests` visible at `as_of` are aggregated in code with per-arm `cost_per_outcome`, `secondary_rate_pct`, and `derived_lift`. Proposed tests include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` from `compute_test_feasibility()`.
- **Evaluator (`code/evaluation/main.py`):** Recomputes every metric, cap, eligibility rule, cutoff check, and cited `source_id` directly from raw `dataset/` SQLite/CSV files without importing `code/core/` or `code/agent/`, and writes `evaluation/evaluation.md`.

## Limitations & Nondeterminism

- LLM calls use `temperature=0.0` and SHA-256 disk caching (`code/cache/llm_calls/`) for reproducibility, though upstream model updates or transient fallbacks between `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` can introduce minor wording differences in `rationale`.
- All numeric allocations, metrics, and budget totals are 100% deterministic.
- `--offline` mode generates a full CSV using only disk caches (`code/cache/`) and deterministic ledger fallback (`offline_ledger_text` marked in `code/traces/<case_id>.json`). In the `output_backup.csv` offline verification run, **0/500** rows used cached sequential-batch planner text and **500/500** used `offline_ledger_text` (while cached interpreter/creative data was reused where available). For final submission, re-run `usage_report.py` and `evaluation/main.py` after the live 500-case run completes.

## AI Tools Used

- **Claude** was used for initial exploratory analysis (which produced `reference_solver.py`).
- **Google Antigravity (Gemini 4 Hydrogen)** was used to design, implement, and test the `code/` solution and evaluator.
- **Gemini API (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-hydrogen`)** powers runtime constraint extraction, multimodal creative inspection, and grounded planning.

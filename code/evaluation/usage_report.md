# Token Usage and Cost Report

- **Token Log:** `code\logs\token_usage.jsonl`
- **Requests in Run:** 500
- **Actual API Cost:** **$0.00** (Google AI Studio Free Tier)
- **Scored Trace Text Source (`code\traces`):** 393/500 rows used model-generated/cached planner text; 107/500 rows used deterministic `offline_ledger_text`.

> **Note:** List-price costs below are **estimates** calculated from reference per-1M-token rates (`input` / `output + thinking`) for budgeting comparison only; actual billed cost was **$0.00**.

## Per-Model Breakdown

| Provider | Model | Live Calls | Cache Hits | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Est. List-Price Cost (USD, estimate) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini | `gemini-3.1-flash-lite` | 17 | 1 | 193,399 | 16,468 | 0 | 209,867 | $0.0259 |
| Google Gemini | `gemini-3.5-flash-lite` | 255 | 62 | 1,891,488 | 315,543 | 0 | 2,207,031 | $0.3154 |
| Google Gemini | `gemini-4-hydrogen` | 22 | 0 | 76,444 | 15,483 | 40,070 | 131,997 | $0.2049 |
| **TOTAL** | **All Models** | **294** | **63** | **2,161,331** | **347,494** | **40,070** | **2,548,895** | **$0.5462** |

## Per-Request Averages

- **Average total tokens / request:** 5,097.8
- **Average input tokens / request:** 4,322.7
- **Average output tokens / request:** 695.0
- **Actual cost / request:** $0.0000 (Free Tier)
- **Estimated list-price cost / request (estimate):** $0.001092

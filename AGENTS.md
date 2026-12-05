# ClaimGuard v2 — Engineering Rules for Codex

## Project Goal
ClaimGuard is a Zero-Trust, policy-grounded health insurance claim pre-checker, unstructured bill parser, and multilingual (English + Hinglish) policy copilot (educational estimate only; never claim insurer approval or guaranteed payout).

## Hard Architectural Rules (Zero-Trust AI)
1. **No LLM math:** Gemini extracts structured rules, parses messy hospital bills, and drafts grounded answers/letters. Plain Python runs all date math, percentage deductions, caps, and rupee arithmetic.
2. **No LLM self-sufficiency:** Python—never the LLM—checks required inputs, verifies quotes, and decides whether evidence is sufficient to calculate.
3. **Chunk-level quote verification:** Never ask the LLM for character offsets. The LLM returns `source_document`, `chunk_id`, and verbatim `quote`. Python verifies the quote exists verbatim inside that exact chunk and attaches `page` and `section` from Python's store.
4. **Approved v2 Stack:** Python 3.12, FastAPI, official `google-genai` SDK, `qdrant-client` (local persistent path mode `./qdrant_data` — NO Docker), `langgraph` + `langgraph-checkpoint-sqlite`, `pypdf`, `rank-bm25`, NumPy, SQLite, vanilla HTML/CSS/JS, `pytest`. Do NOT install LangChain wrappers, LlamaIndex, Chroma, Ollama, PyTorch, or React.
5. **Qdrant API note:** Always use `client.query_points(...)` with `models.Filter` / `models.FieldCondition` / `models.MatchValue` (never deprecated `client.search`).
6. **Verified Gemini Models (Free Tier):** Primary text `gemini-3.5-flash` (fallback `gemini-3.5-flash-lite`, then `gemini-3.8-flash`); embeddings `gemini-embedding-001`.
7. **Secret safety:** Never read, print, hardcode, or commit `.env` or `GEMINI_API_KEY`.
8. **Backward compatibility:** All 37 existing default `pytest` tests (`tests/test_api.py`, `tests/test_calculator_and_verifier.py`, `tests/test_eval_15.py`, `tests/test_retrieval.py`) MUST keep passing at every milestone.

## Deterministic Domain Rules
- **Precedence:** `Add-on Endorsement > Policy Schedule > Base Policy`.
- **Allowed outcomes (strict priority order):**
  1. `Policy Blocker Identified (Waiting Period / Exclusion)`
  2. `Insufficient Evidence — Cannot Determine`
  3. `Pre-Check Estimate (Policy Deductions Apply)`
  4. `Pre-Check Clear (No Policy Blockers Found)`
- **Waiting periods:** Exact calendar months from `policy_start_date` to `admission_date`; requires `continuous_renewal == True`.
- **Fixed deduction order:** `non_payables -> room_rent -> sublimit -> deductible -> copay -> sum_insured_cap`.
- **Supported bill categories (5):** `room`, `surgery_doctor`, `diagnostics`, `pharmacy`, `consumables`.

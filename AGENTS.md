# ClaimGuard — Engineering Rules for Codex

## Project Goal
ClaimGuard is a policy-based health insurance claim pre-checker (educational estimate only; never claim insurer approval or guaranteed payout).

## Hard Architectural Rules (Zero-Trust AI)
1. **No LLM math:** Gemini only extracts structured rules from retrieved chunks. Plain Python runs all date math, percentage deductions, caps, and rupee arithmetic.
2. **No LLM self-sufficiency:** Python—never the LLM—checks required inputs, verifies quotes, and decides whether evidence is sufficient to calculate.
3. **Chunk-level quote verification:** Never ask the LLM for character offsets. The LLM returns `source_document`, `chunk_id`, and verbatim `quote`. Python verifies the quote exists verbatim inside that exact chunk and attaches `page` and `section` from Python's chunk store.
4. **Strict stack:** Python 3.12, FastAPI, official `google-genai` SDK, NumPy, `rank-bm25`, SQLite, vanilla HTML/CSS/JS, `pytest`. Do NOT install LangChain, LlamaIndex, Chroma, FAISS, or React.
5. **Verified models (Free Tier):** Primary text `gemini-3.5-flash` (fallback `gemini-3.5-flash-lite`, then `gemini-3.8-flash`); embeddings `gemini-embedding-001`.
6. **Secret safety:** Never read, print, hardcode, or commit `.env` or `GEMINI_API_KEY`.

## Deterministic Domain Rules
- **Precedence:** `Add-on Endorsement > Policy Schedule > Base Policy`. Same-level conflict → `Insufficient Evidence — Cannot Determine`.
- **Allowed outcomes (strict priority order):**
  1. `Policy Blocker Identified (Waiting Period / Exclusion)` (only if verified and decisive inputs are present)
  2. `Insufficient Evidence — Cannot Determine`
  3. `Pre-Check Estimate (Policy Deductions Apply)`
  4. `Pre-Check Clear (No Policy Blockers Found)`
- **Waiting periods:** Exact calendar months from `policy_start_date` to `admission_date` (covered on/after anniversary date). Requires `continuous_renewal == True`; otherwise `Insufficient Evidence — Cannot Determine`.
- **Fixed deduction order:** `non_payables -> room_rent -> sublimit -> deductible -> copay -> sum_insured_cap`.
- **Supported bill categories (only 5):** `room`, `surgery_doctor`, `diagnostics`, `pharmacy`, `consumables`. Any unknown category triggers `Insufficient Evidence — Cannot Determine`.

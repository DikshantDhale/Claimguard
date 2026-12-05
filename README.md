# ClaimGuard

> **Synthetic demonstration data:** ClaimGuard uses the fixtures in `data/policy_v1.md` and `data/schedules.json`. It provides educational pre-check estimates only. It does not provide insurer approval, guarantee a payout, or constitute financial or legal advice.

## Problem and Track C1

ClaimGuard is a Track C1 health insurance claim pre-checker. It retrieves relevant policy wording, checks the supplied claim and schedule inputs, and produces a deterministic estimate of eligible insurer-side and patient-side amounts after policy deductions. Its outcomes describe the evidence available to this pre-check; only an insurer can make a coverage or payment decision.

## Zero-Trust Architecture

- **Hybrid retrieval:** policy chunks are ranked with BM25 lexical scores and NumPy cosine similarity, combined using reciprocal rank fusion (RRF). Claim retrieval batches its five query embeddings into one `gemini-embedding-001` request, with a single-query fallback.
- **Rule extraction:** `gemini-3.5-flash` extracts structured rules from retrieved chunks. Transient API failures can fall back to `gemini-3.5-flash-lite`, then `gemini-3.8-flash`.
- **Input guardrails and bill parsing:** Indian phone numbers, Aadhaar, PAN, and email addresses are redacted before model calls and audit writes. Deterministic prompt-injection checks block override attempts. `/api/parse-bill` converts pasted bill text or PDF/TXT uploads into a validated draft; unsupported line items remain unmapped for review.
- **Self-correcting claim graph:** LangGraph records guardrail, retrieval, extraction, quote-verification, and calculation spans in SQLite. A failed applicable quote is sent back to extraction with exact verifier feedback, for at most two retries. `/api/precheck` accepts an optional `policy_id` query or body field and returns the report plus a structured trace.
- **Evidence verification:** Python checks each verbatim quote against its exact source chunk and attaches page and section metadata from the local chunk store. Unverified evidence cannot support an estimate.
- **Deterministic decision and calculation:** Python validates required inputs and evidence, applies waiting periods using exact calendar-month rules, and performs rupee arithmetic in the fixed order `non_payables -> room_rent -> sublimit -> deductible -> copay -> sum_insured_cap`. The language model does not calculate amounts or decide whether evidence is sufficient.
- **Audit trail:** SQLite stores pre-check outcomes and traces, including retrieved chunks, extracted and verified rules, and model metadata.

The precedence order is add-on endorsement, policy schedule, then base policy. Unsupported bill categories, unresolved same-level conflicts, or missing required evidence result in `Insufficient Evidence — Cannot Determine`.

## Evaluation

The test suites cover policy evaluation, retrieval and chunking, Qdrant tenant isolation, graph retries and checkpoint persistence, guardrails, bill parsing, calculator/verifier behavior, and API/audit behavior. Offline tests use fake embeddings and extractors; live Gemini calls require credentials and network access.

Run all suites from the repository root:

```bash
pytest
```

The 15-case suite can also be run on its own with `pytest tests/test_eval_15.py`. These tests use synthetic fixtures; they are not evidence of real insurer behavior or approval.

## Local setup

Use Python 3.12. From the repository root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn google-genai qdrant-client pypdf numpy rank-bm25 python-dotenv pydantic pytest httpx langgraph langgraph-checkpoint-sqlite
```

Create a local `.env` file containing your Gemini API key:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

Keep `.env` private; never commit it. Start the app with:

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` for the web interface or `http://127.0.0.1:8000/docs` for the API documentation. Live pre-checks require a valid Gemini API key and network access. The app exposes `/api/health`, `/api/schedules`, `/api/precheck`, and `/api/audit` endpoints.

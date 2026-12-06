# ClaimGuard v2

> **Educational estimate only.** ClaimGuard helps explore policy wording and calculate a pre-check estimate from supplied information. It never represents insurer approval and never guarantees a payout. Only the insurer can decide coverage and payment.

ClaimGuard is a policy-grounded health insurance claim pre-checker, messy bill parser, and English/Hinglish policy copilot. It combines retrieval and language models for document understanding with deterministic Python checks for evidence, eligibility rules, and all rupee arithmetic.

## Problem and Track

**Track 03: LLM Apps — C1: The $15-an-hour expert.** Insurance policy wording and hospital bills are difficult to interpret quickly. ClaimGuard brings relevant clauses, claim details, and bill line items into one review flow, then explains what the supplied evidence supports. It is designed as an educational assistant, not a replacement for an insurer, TPA, clinician, or licensed adviser.

## Architecture

```text
 Public policy PDFs / policy_v1       Bill text, PDF, or claim form
              |                                  |
       pypdf page ingestion             PII masking + injection guard
              |                                  |
     Chunk + page/section metadata       Pydantic messy-bill parser
              |                                  |
              +------> Local Qdrant <-----------+
                       policy_id filter
                  dense + BM25 retrieval
                       RRF ranking
                            |
               Gemini rule/answer extraction
                            |
            Python exact-chunk quote verifier
                    ^               |
                    +-- LangGraph retry loop
                        SQLite checkpoints
                            |
              Deterministic Python decision
               + six-step deduction calculator
                 /                         \
       Claim pre-check                 Policy Q&A / TPA draft
           |                           SSE English/Hinglish
           +--------- SQLite chats/audit --------+
                            |
                 Vanilla web UI + live
                  observability drawer
```

### Components

- **Document ingestion and retrieval:** `pypdf` extracts text page by page. Chunks retain source, page, section, and policy identifiers. Qdrant runs in local persistent mode and filters every dense query by `policy_id`; BM25 is scoped to the same policy. Reciprocal Rank Fusion (RRF) combines lexical and dense rankings.
- **Privacy and input safety:** deterministic guardrails mask Indian phone numbers, Aadhaar, PAN, and email before model calls and audit logging, and block detected prompt-injection attempts.
- **Bill parsing:** Gemini turns messy bill or discharge-summary text into a Pydantic-validated draft. Unsupported items remain visible for review rather than being silently assigned to a supported category.
- **Self-correcting claim workflow:** LangGraph runs guardrails, retrieval, extraction, quote verification, and calculation. Failed applicable quotes trigger bounded retries with verifier feedback. SQLite checkpoints graph state.
- **Evidence and calculation:** Python verifies each verbatim citation against its exact retrieved chunk and obtains page/section from stored metadata. Python checks required inputs and evidence sufficiency, applies exact calendar-month waiting periods, and performs all arithmetic. Deduction order is `non_payables -> room_rent -> sublimit -> deductible -> copay -> sum_insured_cap`.
- **Policy copilot and drafts:** policy Q&A streams English or Hinglish responses grounded in verified policy clauses. Chat sessions persist in SQLite. The TPA pre-authorization checklist and claim-dispute draft generator cites verified clauses and pages.
- **Review interface:** the zero-dependency HTML/CSS/JS UI includes policy selection and upload, claim pre-check, bill auto-fill, saved chats, and a live observability drawer for graph spans, retries, retrieval scores, guardrail status, and audit history.

Rule precedence is **Add-on Endorsement > Policy Schedule > Base Policy**. Supported bill categories are `room`, `surgery_doctor`, `diagnostics`, `pharmacy`, and `consumables`. The model extracts and explains; it does not decide whether evidence is sufficient or perform policy math.

## Evaluation and Live Benchmark

The repository's latest live run is recorded in [`evals/latest_benchmark.json`](evals/latest_benchmark.json) (created **2026-12-06**). It is a three-scenario Gemini comparison on synthetic `policy_v1`, plus prompt-injection and real-policy retrieval checks.

| Scenario | 1-shot verified rules | LangGraph verified rules | LangGraph result | Estimate | Retries |
|---|---:|---:|---|---:|---:|
| Cataract with itemized bill | 15/15 | 12/12 | Pre-Check Estimate (Policy Deductions Apply) | ₹36,000 of ₹77,000 | 1 |
| Accident admission | 12/12 | 12/12 | Pre-Check Estimate (Policy Deductions Apply) | ₹86,400 of ₹96,000 | 0 |
| Hinglish pre-existing condition | 0/0 | 12/12 | Policy Blocker Identified (Waiting Period / Exclusion) | ₹0 of ₹12,000 | 0 |

The 1-shot runs had zero failed quotes across the three cases; LangGraph also ended with zero failed quotes in all three. Live model latency varied by case: 1-shot was 7.16–9.15 seconds, while LangGraph was 20.71–48.71 seconds. The LangGraph run used `gemini-3.5-flash-lite` for these scenarios.

The latest project verification reports **53 passing pytest tests**, including the **15-case deterministic evaluation suite**. The live benchmark blocked **2/2 prompt-injection attacks** at the input guard node. Retrieval checks against the real `hdfc_arogya_sanjeevani` PDF returned **3 hits each** for room-rent limits, pre-existing disease waiting period, and permanent exclusions (9 hits across 3 queries). These are retrieval hits, not a claim that the app has established coverage for a real person.

Run the live benchmark with `venv/bin/python evals/run_live_eval.py`; it requires Gemini credentials and network access and updates `evals/latest_benchmark.json`.

## Limitations and Trade-offs

- Scanned image-only PDFs are not OCR'd; ingestion needs extractable PDF text. OCR is out of scope.
- `policy_v1` is synthetic and is used as the deterministic math benchmark. Real HDFC and SBI Arogya Sanjeevani PDFs are also indexed for retrieval demonstrations; their presence does not validate a claim or establish that a policy is current or applicable to a user.
- Live evaluation covers three synthetic claim scenarios and two injection attempts. It is a small demonstration set, not a broad clinical, actuarial, or insurer accuracy study.
- Model extraction, latency, and availability can vary. Quotes are checked against retrieved chunks, but users should review cited policy wording and supplied inputs.
- Results depend on complete and correct claim, schedule, and policy evidence. Missing or conflicting evidence should produce an insufficient-evidence result, not a promise of payment.

## Disclosure

- **Open-source libraries and UI technologies:** Python 3.12, FastAPI, official `google-genai` SDK, `qdrant-client` (local persistent store), `langgraph`, `langgraph-checkpoint-sqlite`, `pypdf`, `rank-bm25`, NumPy, SQLite, Pydantic, `python-dotenv`, Uvicorn, pytest, HTTPX, and vanilla HTML/CSS/JavaScript. The Qdrant integration uses `query_points` with policy filters; it does not require Docker.
- **External API and models:** Google Gemini API; primary text model `gemini-3.5-flash`, fallbacks `gemini-3.5-flash-lite` and `gemini-3.8-flash`, and embedding model `gemini-embedding-001`. The live benchmark records the specific model used for each run.
- **Policy documents:** synthetic `data/policy_v1.md`; public HDFC and SBI Arogya Sanjeevani policy PDFs under `data/policies/`. These documents are included as policy text examples and are not endorsements by the insurers.
- **AI coding tools:** OpenAI Codex was used to develop and document this project. Gemini is used by the application for extraction, bill parsing, and grounded response drafting.

## Quickstart

Use Python 3.12 from the repository root:

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install fastapi uvicorn google-genai qdrant-client pypdf numpy rank-bm25 python-dotenv pydantic pytest httpx langgraph langgraph-checkpoint-sqlite
```

Create a local `.env` file containing your API key (keep it private and do not commit it):

```dotenv
GEMINI_API_KEY=your_api_key_here
```

Start the app, then open `http://127.0.0.1:8000`:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Run the test suite and live evaluation:

```bash
pytest -v
venv/bin/python evals/run_live_eval.py
```

The API documentation is available at `http://127.0.0.1:8000/docs`. Live Gemini features need a valid `GEMINI_API_KEY` and network access.

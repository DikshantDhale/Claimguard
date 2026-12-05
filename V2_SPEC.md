# ClaimGuard v2 — 3-Milestone Implementation Spec

All 37 existing default pytest tests MUST remain passing after every milestone. Keep `data/policy_v1.md` indexed as `policy_v1` (synthetic benchmark policy) alongside real uploaded/preloaded Indian policy PDFs.

---

## Milestone 1: Real PDF Ingestion + Qdrant Multi-Tenant Hybrid Vector Store
Build:
1. `src/pdf_loader.py`:
   - Extracts text page-by-page from `.pdf` files using `pypdf.PdfReader` (and supports `.md`/`.txt` cleanly).
   - Splits pages into heading/paragraph-aware overlapping chunks (~900-1200 chars, ~150 char overlap) preserving metadata: `policy_id`, `source_document`, `page` (1-indexed), `section` (best detected heading or `"Page X"`), `chunk_id` (deterministic per policy), `policy_hash` (SHA-256), and verbatim `text`.
   - Rejects empty/scanned image-only PDFs with a clear error message explaining OCR is out of scope.
2. `src/vector_store.py`:
   - Uses `qdrant_client.QdrantClient(path=...)` in local persistent disk mode (`./qdrant_data` by default, injectable `:memory:` or `tmp_path` for fast tests).
   - Collection `claimguard_policies` (Cosine distance, vector size inferred from embeddings or 3072 for `gemini-embedding-001`; supports injectable dummy embedder for offline tests).
   - Stores chunks as points with full payload (`policy_id`, `source_document`, `page`, `section`, `chunk_id`, `policy_hash`, `text`).
   - Supports CRUD: `upsert_policy(policy_id, chunks, embeddings)`, `list_policies()`, `get_policy_chunks(policy_id)`, `delete_policy(policy_id)` using Qdrant `FilterSelector` on `policy_id` (GDPR/multi-tenant isolation).
   - Hybrid search `hybrid_search(policy_id, query, query_vector, top_k=6)`:
     - Dense retrieval via `client.query_points(..., query_filter=Filter(must=[FieldCondition(key="policy_id", match=MatchValue(value=policy_id))]), with_payload=True)`
     - Lexical BM25 (`rank-bm25`) strictly scoped to chunks of that same `policy_id`
     - Reciprocal Rank Fusion (RRF, k=60) returning chunks with dense score, BM25 score, and fused RRF score.
   - Zero cross-tenant leakage: searching `policy_A` must NEVER return chunks from `policy_B`.
3. `src/policy_registry.py` + FastAPI endpoints in `app.py`:
   - On startup (or lazily), registers `policy_v1` (`data/policy_v1.md`) and any `.pdf` files present in `data/policies/` without re-embedding already indexed `policy_hash` files.
   - `GET /api/policies` -> lists indexed policies (`policy_id`, `display_name`, `source_document`, `chunk_count`, `is_synthetic`, `policy_hash`).
   - `POST /api/policies/upload` -> accepts multipart `.pdf` or `.md`/`.txt` upload, validates size/text, chunks, embeds in batches, upserts into Qdrant, returns metadata.
   - `DELETE /api/policies/{policy_id}` -> deletes uploaded policy from Qdrant (protecting `policy_v1` from deletion).
4. `tests/test_v2_qdrant.py`:
   - Offline tests (using `:memory:` Qdrant + deterministic fake embedder + generated test PDFs via `pypdf.PdfWriter` or in-memory text) verifying: PDF chunking & page preservation, multi-tenant `policy_id` isolation (zero leakage), hybrid RRF fusion, upsert/delete CRUD, and `/api/policies` + upload/delete endpoints.

---

## Milestone 2: Guardrails + Messy Bill Parser + LangGraph Self-Correcting Pipeline
Build:
1. `src/guardrails.py`:
   - `mask_pii(text) -> tuple[str, list[str]]`: regex-redacts Indian phone numbers, Aadhaar (12-digit), PAN, and email addresses into `[REDACTED_PHONE]`, `[REDACTED_AADHAAR]`, `[REDACTED_PAN]`, `[REDACTED_EMAIL]` before LLM calls and audit logging.
   - `detect_prompt_injection(text) -> tuple[bool, list[str]]`: deterministic input guardrail catching direct/indirect override attempts (e.g., "ignore previous instructions", "system prompt", "approve 100%", "bypass exclusions", "override waiting period", role hijacking).
2. `src/bill_parser.py`:
   - Uses Gemini structured JSON (`temperature=0`, fallback chain) to parse messy unstructured hospital bills / discharge summaries / Hinglish descriptions into a validated Pydantic `ParsedBillDraft` matching `ClaimInput` fields (`treatment`, `admission_date`, `daily_room_rent`, `is_accident`, `is_pre_existing`, `itemized_expenses`, `unmapped_items`, `missing_fields`, `confidence_notes`), applying `mask_pii` and `detect_prompt_injection` first.
   - Exposes `POST /api/parse-bill` (accepts raw text or uploaded bill `.pdf`/`.txt`).
3. `src/graph.py`:
   - LangGraph `StateGraph` compiled with `SqliteSaver` (`sqlite3.connect("checkpoints.sqlite", check_same_thread=False)` or injectable path for tests).
   - Explicit `ClaimGraphState` TypedDict tracking: `claim`, `policy_id`, `thread_id`, `pii_redactions`, `injection_blocked`, `retrieved_chunks`, `extracted_rules`, `verified_rules`, `failed_quotes`, `retry_count` (hard cap `MAX_RETRIES = 2`), `report`, `spans` (node name, duration_ms, status, summary).
   - Nodes & conditional edges:
     1. `guardrail_input` -> blocks injection cleanly (returning safe refusal report) & masks PII.
     2. `retrieve_clauses` -> Qdrant + BM25 hybrid retrieval filtered strictly to `policy_id`.
     3. `extract_rules` -> Gemini extraction (receives `verifier_feedback` if `retry_count > 0`).
     4. `verify_quotes` -> Python verbatim chunk verifier.
     5. Conditional router: if any applicable rule failed quote verification AND `retry_count < 2`, increment `retry_count` and route back to `extract_rules` with exact failed-quote feedback; otherwise proceed to `calculate_payout`.
     6. `calculate_payout` -> runs existing deterministic `calculator.py` engine and records span summary.
   - Wire `POST /api/precheck` to accept optional `policy_id` (defaults to `policy_v1`) and run through `src/graph.py`, returning both the existing `report` fields AND a structured `trace` object (LangGraph node path, spans, retries, Qdrant chunks with scores, PII redactions, model/token stats).
4. `tests/test_v2_graph_guardrails.py`:
   - Offline tests with mock extractor verifying: PII redaction, prompt-injection blocking, LangGraph self-correction loop firing on a tampered/paraphrased quote and succeeding on retry #1, hard stop after `MAX_RETRIES=2`, SQLite checkpointer state persistence, and `POST /api/parse-bill` validation.

---

## Milestone 3: Streaming English/Hinglish Policy Q&A, Persistent Chat, Action Drafts, Upgraded UI & Live Eval
Build:
1. `src/chat_agent.py` + SQLite chat session persistence (`src/chat_store.py`):
   - Persists multi-turn chat sessions (`chat_sessions`, `chat_messages` tables in SQLite; never persists system prompt so code prompt updates apply immediately).
   - Endpoints:
     - `GET /api/chats`, `GET /api/chats/{session_id}`, `DELETE /api/chats/{session_id}`
     - `POST /api/chat/stream` -> Server-Sent Events (SSE) streaming Policy Q&A grounded strictly in the chosen `policy_id` from Qdrant hybrid search. Supports English & Hinglish questions, checks input guardrails, retrieves chunks, verifies cited quotes, refuses cleanly when the policy does not contain the answer, and saves turns to SQLite.
     - `POST /api/draft-letter` -> generates a cited TPA Pre-Authorization Checklist or Claim Dispute Email strictly referencing verified clauses/page numbers from the pre-check report.
2. Upgraded `static/index.html` (clean zero-dependency vanilla HTML/CSS/JS):
   - Top **Policy Selector & Upload PDF** bar (shows preloaded real Indian policy PDFs + `policy_v1` benchmark + live PDF upload + delete button).
   - 3 clean tabs/workspaces:
     - **Claim Pre-Checker:** Includes a **"Paste Messy Hospital Bill / Discharge Summary → Auto-Fill"** box above the editable form + 4 preset buttons + rupee breakdown + verified clause citations + **"Draft Cited TPA Checklist / Appeal Email"** button.
     - **Ask Your Policy (English / Hinglish):** Resumable saved chat sidebar + streaming chat UI with verified page/section quote badges.
     - **Under the Hood (Observability & Audit):** Expandable live LangGraph trace viewer (node spans, retries, Qdrant vs BM25 scores, PII/injection guardrail status, token/latency metrics) + clickable SQLite audit history.
3. `evals/run_live_eval.py`:
   - Runs a real live Gemini benchmark comparing **1-shot extraction vs. LangGraph self-correction** across realistic scenarios + prompt-injection attacks + real policy retrieval checks, printing a Markdown results table and saving `evals/latest_benchmark.json`.
4. `tests/test_v2_chat_and_ui.py`:
   - Tests persistent chat CRUD, SSE streaming endpoint (mocked Gemini), TPA letter draft endpoint, and UI HTML serving.

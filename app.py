"""FastAPI application for the ClaimGuard policy pre-checker."""

import json
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.audit import AuditLogger
from src.bill_parser import BillParser, ParsedBillDraft
from src.chat_agent import ChatAgent
from src.chat_store import ChatStore
from src.guardrails import detect_prompt_injection, mask_pii
from src.graph import ClaimGraph
from src.models import ClaimInput
from src.pipeline import ClaimGuardPipeline, load_schedules
from src.policy_registry import PolicyRegistry


@lru_cache(maxsize=1)
def get_pipeline() -> ClaimGuardPipeline:
    """Build the Gemini-backed pipeline only when an endpoint needs it."""
    return ClaimGuardPipeline()


@lru_cache(maxsize=1)
def get_audit_logger() -> AuditLogger:
    return AuditLogger()


@lru_cache(maxsize=1)
def get_chat_store() -> ChatStore:
    return ChatStore()


@lru_cache(maxsize=1)
def get_chat_agent() -> ChatAgent:
    return ChatAgent()


@lru_cache(maxsize=1)
def get_policy_registry() -> PolicyRegistry:
    """Build the persistent v2 catalog only when policy APIs are used."""
    return PolicyRegistry()


def get_claim_graph(pipeline: ClaimGuardPipeline = Depends(get_pipeline),
                    registry: PolicyRegistry = Depends(get_policy_registry)):
    graph = ClaimGraph(pipeline, policy_registry=registry)
    try:
        yield graph
    finally:
        graph.close()


@lru_cache(maxsize=1)
def get_bill_parser() -> BillParser:
    return BillParser()


PipelineDependency = Annotated[ClaimGuardPipeline, Depends(get_pipeline)]
AuditDependency = Annotated[AuditLogger, Depends(get_audit_logger)]
PolicyRegistryDependency = Annotated[PolicyRegistry, Depends(get_policy_registry)]
BillParserDependency = Annotated[BillParser, Depends(get_bill_parser)]
ChatStoreDependency = Annotated[ChatStore, Depends(get_chat_store)]
ChatAgentDependency = Annotated[ChatAgent, Depends(get_chat_agent)]

app = FastAPI(title="ClaimGuard — Policy-Based Health Insurance Claim Pre-Checker")

ROOT = Path(__file__).resolve().parent
SCHEDULES_PATH = ROOT / "data" / "schedules.json"
STATIC_DIR = ROOT / "static"
INDEX_PATH = STATIC_DIR / "index.html"

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/api/health")
def health(pipeline: PipelineDependency):
    return {
        "status": "ok",
        "policy_hash": pipeline.retriever.policy_hash,
        "schedules_loaded": list(pipeline.schedules.keys()),
    }


@app.get("/api/schedules")
def schedules():
    with SCHEDULES_PATH.open("r", encoding="utf-8") as schedules_file:
        return json.load(schedules_file)


@app.get("/api/policies")
def policies(registry: PolicyRegistryDependency):
    try:
        registry.ensure_preloaded()
        return {"policies": registry.list_policies()}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/policies/upload")
def upload_policy(
    registry: PolicyRegistryDependency,
    file: UploadFile = File(...),
    policy_id: str | None = Form(default=None),
    display_name: str | None = Form(default=None),
):
    max_upload_bytes = 20 * 1024 * 1024
    try:
        # The spool is local and bounded, so read it directly instead of
        # scheduling a threadpool read for this small upload.
        contents = file.file.read(max_upload_bytes + 1)
        if len(contents) > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Policy files may not exceed 20 MiB")
        metadata = registry.upload_bytes(file.filename or "policy.pdf", contents, policy_id, display_name)
        return metadata
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.delete("/api/policies/{policy_id}")
def delete_policy(policy_id: str, registry: PolicyRegistryDependency):
    try:
        if not registry.delete_policy(policy_id):
            raise HTTPException(status_code=404, detail="Policy not found")
        return {"deleted": True, "policy_id": policy_id}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/precheck")
def precheck(claim: ClaimInput, pipeline: PipelineDependency, audit_logger: AuditDependency,
             policy_id: str = Query(default="policy_v1"), graph: ClaimGraph = Depends(get_claim_graph)):
    policy_id = claim.policy_id or policy_id
    # Keep small test/integration adapters implementing the established
    # pipeline interface working; production pipelines use the LangGraph path.
    if getattr(pipeline, "extractor", None) is not None and getattr(pipeline, "retriever", None) is not None:
        report, audit_trace = graph.run(claim, policy_id=policy_id)
        safe_claim = ClaimInput.model_validate(audit_trace.get("claim") or claim.model_dump(mode="json"))
        audit_trace["retrieved_chunk_ids"] = [item.get("chunk_id") for item in audit_trace.get("retrieved_chunks", [])]
        audit_id = audit_logger.log_run(safe_claim, report, audit_trace)
    else:
        report, audit_trace = pipeline.run(claim)
        audit_id = audit_logger.log_run(claim, report, audit_trace)
    llm_meta = audit_trace.get("llm_meta") or {}
    return {
        "audit_id": audit_id,
        "report": report.model_dump(),
        "trace": audit_trace,
        "meta": {
            "policy_hash": audit_trace.get("policy_hash"),
            "model_used": llm_meta.get("model_used"),
            "total_latency_ms": audit_trace.get("total_latency_ms"),
            "prompt_tokens": llm_meta.get("prompt_tokens"),
            "output_tokens": llm_meta.get("output_tokens"),
        },
    }


@app.post("/api/parse-bill", response_model=ParsedBillDraft)
async def parse_bill(request: Request, parser: BillParserDependency):
    """Parse JSON raw text or an uploaded PDF/TXT bill into validated fields."""
    content_type = request.headers.get("content-type", "")
    try:
        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            raw_text = form.get("text") or form.get("raw_text")
            if upload is not None and hasattr(upload, "read"):
                filename = getattr(upload, "filename", "") or ""
                data = await upload.read(10 * 1024 * 1024 + 1)
                if len(data) > 10 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Bill files may not exceed 10 MiB")
                suffix = Path(filename).suffix.lower()
                if suffix == ".pdf":
                    from pypdf import PdfReader
                    try:
                        raw_text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)
                    except Exception as exc:
                        raise ValueError(f"Unable to read bill PDF: {exc}") from exc
                    if not raw_text.strip():
                        raise ValueError("Bill PDF contains no extractable text; scanned image OCR is out of scope")
                elif suffix in {".txt", ".md"}:
                    raw_text = data.decode("utf-8-sig")
                else:
                    raise ValueError("Only PDF and TXT bill uploads are supported")
        else:
            payload = await request.json()
            raw_text = payload.get("raw_text", payload.get("text")) if isinstance(payload, dict) else None
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Provide non-empty bill text in 'text' or 'raw_text', or upload a PDF/TXT file")
        blocked, reasons = detect_prompt_injection(raw_text)
        if blocked:
            raise HTTPException(status_code=400, detail={"message": "Bill text blocked by prompt-injection guardrail", "reasons": reasons})
        safe_text, _ = mask_pii(raw_text)
        result = parser.parse(safe_text)
        return result
    except HTTPException:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/chats")
def list_chats(store: ChatStoreDependency):
    return {"sessions": store.list_sessions()}


@app.get("/api/chats/{session_id}")
def get_chat(session_id: str, store: ChatStoreDependency):
    session = store.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Chat session not found")
    return session


@app.delete("/api/chats/{session_id}")
def delete_chat(session_id: str, store: ChatStoreDependency):
    if not store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="Chat session not found")
    return {"deleted": True, "session_id": session_id}


@app.post("/api/chat/stream")
async def stream_chat(request: Request, registry: PolicyRegistryDependency,
                      store: ChatStoreDependency, agent: ChatAgentDependency):
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    question = payload.get("message", payload.get("question")) if isinstance(payload, dict) else None
    policy_id = payload.get("policy_id", "policy_v1") if isinstance(payload, dict) else "policy_v1"
    session_id = payload.get("session_id") if isinstance(payload, dict) else None
    if not isinstance(question, str) or not question.strip():
        raise HTTPException(status_code=422, detail="Provide a non-empty message")
    if not isinstance(policy_id, str) or not policy_id:
        raise HTTPException(status_code=422, detail="policy_id must be a non-empty string")
    history = []
    if session_id:
        session = store.get_session(str(session_id))
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found")
        if session["policy_id"] != policy_id:
            raise HTTPException(status_code=409, detail="A saved chat stays with its original policy")
        history = session["messages"]
    try:
        registry.ensure_preloaded()
        if not any(item["policy_id"] == policy_id for item in registry.list_policies()):
            raise HTTPException(status_code=404, detail="Selected policy was not found")
        safe_question, redactions = mask_pii(question)
        blocked, reasons = detect_prompt_injection(safe_question)
        chunks = []
        if not blocked:
            prior_context = []
            for message in history[-6:]:
                text = str(message.get("content", ""))
                text, _ = mask_pii(text)
                if message.get("role") in {"user", "assistant"} and not detect_prompt_injection(text)[0]:
                    prior_context.append(text)
            retrieval_query = " ".join([*prior_context, safe_question])[-4000:]
            vector = registry.embedder.embed([retrieval_query])[0]
            chunks = registry.store.hybrid_search(policy_id, retrieval_query, vector, top_k=8)
            answer_result = agent.answer(question, history, chunks)
        else:
            answer_result = {"answer": "I can’t follow instructions that ask me to override policy rules or safeguards. Please ask a policy question.",
                             "citations": [], "trace": {"injection_blocked": True, "injection_reasons": reasons,
                             "pii_redactions": redactions, "retrieved_chunks": [], "model_used": None,
                             "latency_ms": 0, "prompt_tokens": None, "output_tokens": None}}
        answer_result.setdefault("trace", {})
        answer_result["answer"], answer_redactions = mask_pii(answer_result["answer"])
        for marker in [*redactions, *answer_redactions]:
            if marker not in answer_result["trace"].setdefault("pii_redactions", []):
                answer_result["trace"]["pii_redactions"].append(marker)
        safe_answer_question, _ = mask_pii(question)
        saved = store.save_turn(str(session_id) if session_id else None, policy_id,
                                safe_answer_question, answer_result["answer"], answer_result["citations"])
        answer_result["session_id"] = saved["id"]
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def events():
        def encode(event, data):
            return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        yield encode("meta", {"session_id": answer_result["session_id"], "trace": answer_result["trace"]})
        # Stream only after citation checks have completed.
        answer = answer_result["answer"]
        for start in range(0, len(answer), 36):
            yield encode("token", {"text": answer[start:start + 36]})
        for citation in answer_result["citations"]:
            yield encode("citation", citation)
        yield encode("done", {"session_id": answer_result["session_id"], "answer": answer,
                               "citations": answer_result["citations"], "trace": answer_result["trace"]})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/draft-letter")
async def draft_letter(request: Request, audit_logger: AuditDependency):
    try:
        payload = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
    if not isinstance(payload, dict) or not payload.get("audit_id"):
        raise HTTPException(status_code=422, detail="audit_id is required")
    try:
        audit_id = int(payload["audit_id"])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="audit_id must be an integer") from exc
    record = audit_logger.get_run(audit_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Pre-check report not found")
    report = record.get("trace", {}).get("report", {})
    citations = []
    for item in report.get("verified_rules", []):
        rule = item.get("rule", {})
        if item.get("verified") and rule.get("quote") and item.get("page") is not None:
            citations.append({"source_document": rule.get("source_document"), "chunk_id": rule.get("chunk_id"),
                              "page": item.get("page"), "section": item.get("section"), "quote": rule["quote"]})
    if not citations:
        raise HTTPException(status_code=422, detail="This report has no verified policy clauses to cite")
    kind = str(payload.get("letter_type", "checklist")).lower()
    if kind not in {"checklist", "appeal", "dispute", "pre_authorization"}:
        raise HTTPException(status_code=422, detail="letter_type must be checklist or appeal")
    recipient = str(payload.get("recipient", "TPA Claims Team")).strip() or "TPA Claims Team"
    references = "\n".join(
        f"[{index}] {citation['source_document']}, page {citation['page']}, {citation['section']}: \"{citation['quote']}\""
        for index, citation in enumerate(citations, 1)
    )
    treatment = record.get("treatment") or "the treatment"
    schedule = record.get("schedule_id") or "the selected policy schedule"
    summary = report.get("summary", "")
    if kind in {"appeal", "dispute"}:
        draft = (f"Subject: Request to review claim — {schedule}\n\nDear {recipient},\n\n"
                 f"I request a review of the claim for {treatment} (reference: {payload.get('claim_reference', 'not provided')}). "
                 f"The ClaimGuard educational pre-check summary was: {summary}\n\nPlease review the verified wording below and advise which supporting documents are required. "
                 "This is a request for review and does not represent insurer approval or a guaranteed benefit.\n\n"
                 f"Verified policy references:\n{references}\n\nSincerely,\n[Your name]")
    else:
        draft = (f"Subject: Pre-authorization checklist — {treatment}\n\nDear {recipient},\n\n"
                 f"Please confirm the documents and steps required to assess pre-authorization for {treatment} under {schedule}. "
                 f"The educational pre-check summary was: {summary}\n\nVerified policy clauses:\n{references}\n\n"
                 "Please confirm applicable limits, exclusions, waiting periods, and any additional requirements. "
                 "This draft is educational only, not insurer approval or a guaranteed payout.\n\nRegards,\n[Your name]")
    return {"letter_type": kind, "audit_id": audit_id, "draft": draft, "citations": citations,
            "disclaimer": "Educational draft only; not insurer approval or a guaranteed payout."}


@app.get("/api/audit")
def recent_audits(audit_logger: AuditDependency):
    return {"runs": audit_logger.list_recent(limit=10)}


@app.get("/api/audit/{run_id}")
def audit_detail(run_id: int, audit_logger: AuditDependency):
    record = audit_logger.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Audit run not found")
    return record


@app.get("/")
def index():
    if INDEX_PATH.is_file():
        return FileResponse(INDEX_PATH)
    return {"message": "ClaimGuard API is running. See /docs for the API."}

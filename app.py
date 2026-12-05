"""FastAPI application for the ClaimGuard policy pre-checker."""

import json
from io import BytesIO
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.audit import AuditLogger
from src.bill_parser import BillParser, ParsedBillDraft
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

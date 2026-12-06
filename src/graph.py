"""Zero-trust LangGraph pipeline for policy-grounded claim prechecks."""

from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from src.calculator import evaluate_claim
from src.chunker import PolicyChunk
from src.guardrails import detect_prompt_injection, mask_pii
from src.models import ClaimInput, PreCheckReport
from src.verifier import validate_inputs, verify_rules

MAX_RETRIES = 2


class ClaimGraphState(TypedDict, total=False):
    claim: dict[str, Any]
    policy_id: str
    thread_id: str
    pii_redactions: list[str]
    injection_blocked: bool
    injection_reasons: list[str]
    retrieved_chunks: list[dict[str, Any]]
    extracted_rules: list[dict[str, Any]]
    verified_rules: list[dict[str, Any]]
    failed_quotes: list[dict[str, Any]]
    retry_count: int
    verifier_feedback: str
    report: dict[str, Any]
    spans: list[dict[str, Any]]
    node_path: list[str]
    llm_meta: dict[str, Any]
    input_issues: list[str]
    policy_hash: str | None


def _chunk_dict(chunk: Any) -> dict[str, Any]:
    if isinstance(chunk, dict):
        nested = chunk.get("chunk")
        if isinstance(nested, dict):
            return {**nested, **{k: v for k, v in chunk.items() if k != "chunk"}}
        return dict(chunk)
    return {key: getattr(chunk, key) for key in ("source_document", "chunk_id", "page", "section", "text")}


def _chunk_model(chunk: dict[str, Any]) -> PolicyChunk:
    return PolicyChunk(chunk_id=chunk["chunk_id"], source_document=chunk["source_document"],
                       page=int(chunk.get("page", 1)), section=chunk.get("section", "Page 1"),
                       text=chunk.get("text", ""))


class ClaimGraph:
    """Build and execute the guardrail, retrieval, extraction, verification graph.

    `pipeline` supplies the established schedules, Gemini extractor, calculator
    input verifier, and (for policy_v1) the existing hybrid retriever. A
    registry can be supplied to enable policy-scoped Qdrant retrieval.
    """

    def __init__(self, pipeline=None, *, schedules=None, extractor=None, retriever=None,
                 policy_registry=None, checkpoint_path: str | Path = "checkpoints.sqlite"):
        self.pipeline = pipeline
        self.schedules = schedules if schedules is not None else getattr(pipeline, "schedules", {})
        self.extractor = extractor if extractor is not None else getattr(pipeline, "extractor", None)
        self.retriever = retriever if retriever is not None else getattr(pipeline, "retriever", None)
        self.policy_registry = policy_registry
        self.checkpoint_path = str(checkpoint_path)
        if self.checkpoint_path == ":memory:":
            self.connection = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            Path(self.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.checkpoint_path, check_same_thread=False)
        self.checkpointer = SqliteSaver(self.connection)
        self.checkpointer.setup()
        builder = StateGraph(ClaimGraphState)
        builder.add_node("guardrail_input", self._guardrail_input)
        builder.add_node("retrieve_clauses", self._retrieve_clauses)
        builder.add_node("extract_rules", self._extract_rules)
        builder.add_node("verify_quotes", self._verify_quotes)
        builder.add_node("calculate_payout", self._calculate_payout)
        builder.add_edge(START, "guardrail_input")
        builder.add_conditional_edges("guardrail_input", self._after_guardrail,
                                      {"blocked": END, "continue": "retrieve_clauses"})
        builder.add_edge("retrieve_clauses", "extract_rules")
        builder.add_edge("extract_rules", "verify_quotes")
        builder.add_conditional_edges("verify_quotes", self._after_verification,
                                      {"retry": "extract_rules", "calculate": "calculate_payout"})
        builder.add_edge("calculate_payout", END)
        self.graph = builder.compile(checkpointer=self.checkpointer)

    @staticmethod
    def _record(state: ClaimGraphState, name: str, started: float, status: str, summary: str) -> dict:
        elapsed = round((time.perf_counter() - started) * 1000, 2)
        return {"spans": [*state.get("spans", []), {"node": name, "duration_ms": elapsed,
                                                       "status": status, "summary": summary}],
                "node_path": [*state.get("node_path", []), name]}

    def _guardrail_input(self, state: ClaimGraphState) -> dict:
        started = time.perf_counter()
        raw_claim = dict(state["claim"])
        combined = "\n".join([str(raw_claim.get("treatment", "")), *map(str, raw_claim.get("itemized_expenses", {}).keys())])
        blocked, reasons = detect_prompt_injection(combined)
        redactions: list[str] = []
        for key in ("treatment",):
            raw_claim[key], found = mask_pii(str(raw_claim.get(key, "")))
            redactions.extend(marker for marker in found if marker not in redactions)
        safe_claim = ClaimInput.model_validate(raw_claim)
        result = {"claim": safe_claim.model_dump(mode="json"), "pii_redactions": redactions,
                  "injection_blocked": blocked, "injection_reasons": reasons}
        result.update(self._record(state, "guardrail_input", started, "blocked" if blocked else "ok",
                                   ", ".join(reasons) if blocked else f"PII redactions: {len(redactions)}"))
        if blocked:
            total = round(sum(safe_claim.itemized_expenses.values()), 2)
            report = PreCheckReport(outcome="Insufficient Evidence — Cannot Determine",
                summary="The request was blocked by the prompt-injection guardrail; no policy evaluation was run.",
                total_claimed=total, estimated_insurer_payable=None, estimated_patient_payable=None,
                missing_information=["Provide claim details without instructions to override policy rules."],
                blockers=["Prompt-injection input detected."],
                caveats=["Educational estimate only; this is not insurer approval and does not guarantee a payout."])
            result["report"] = report.model_dump(mode="json")
        return result

    @staticmethod
    def _after_guardrail(state: ClaimGraphState) -> str:
        return "blocked" if state.get("injection_blocked") else "continue"

    def _retrieve_clauses(self, state: ClaimGraphState) -> dict:
        started = time.perf_counter()
        claim = ClaimInput.model_validate(state["claim"])
        policy_id = state.get("policy_id", "policy_v1")
        schedule = self.schedules.get(claim.schedule_id)
        chunks: list[dict[str, Any]] = []
        policy_hash = None
        if schedule is not None and self.policy_registry is not None:
            self.policy_registry.ensure_preloaded()
            metadata = next((item for item in self.policy_registry.list_policies() if item["policy_id"] == policy_id), None)
            if metadata:
                policy_hash = metadata.get("policy_hash")
                categories = ", ".join(claim.itemized_expenses)
                active = ", ".join(schedule.endorsements) or "none stated"
                queries = [
                    f"{claim.treatment} waiting period and disease-specific sub-limits",
                    f"permanent exclusions and non-payable items for {claim.treatment}, bill categories {categories}",
                    f"room rent limit, proportionate deduction, associated medical expenses for {claim.treatment}",
                    f"deductible, co-payment, sum insured and active endorsements {active}",
                    "definitions, precedence hierarchy, mandatory order of claim deductions",
                ]
                # Embed the full query set in one request, then search each
                # purpose separately so a broad treatment match cannot crowd
                # out mandatory deduction-order or non-payable evidence.
                vectors = self.policy_registry.embedder.embed(queries)
                if len(vectors) != len(queries):
                    raise ValueError("Batch embedding response did not contain all retrieval query vectors")
                selected: dict[str, tuple[float, int, dict[str, Any]]] = {}
                sequence = 0
                for query, vector in zip(queries, vectors):
                    for item in self.policy_registry.store.hybrid_search(policy_id, query, vector, top_k=3):
                        chunk = _chunk_dict(item)
                        rank_score = float(item.get("rrf_score", 0.0))
                        previous = selected.get(chunk["chunk_id"])
                        if previous is None or rank_score > previous[0]:
                            selected[chunk["chunk_id"]] = (rank_score, sequence, chunk)
                        sequence += 1
                chunks = [item[2] for item in sorted(selected.values(), key=lambda item: (-item[0], item[1]))]
        if not chunks and policy_id == "policy_v1" and self.retriever is not None:
            chunks = [_chunk_dict(item) for item in self.retriever.retrieve_for_claim(
                claim.treatment, list(claim.itemized_expenses), schedule.endorsements if schedule else [])]
            policy_hash = getattr(self.retriever, "policy_hash", None)
        update = {"retrieved_chunks": chunks, "policy_hash": policy_hash}
        update.update(self._record(state, "retrieve_clauses", started, "ok" if chunks else "empty",
                                   f"Retrieved {len(chunks)} chunks for {policy_id}"))
        return update

    def _extract_rules(self, state: ClaimGraphState) -> dict:
        started = time.perf_counter()
        retry_count = state.get("retry_count", 0)
        if state.get("failed_quotes") and retry_count < MAX_RETRIES:
            retry_count += 1
        claim = ClaimInput.model_validate(state["claim"])
        schedule = self.schedules.get(claim.schedule_id)
        if schedule is None or not state.get("retrieved_chunks") or self.extractor is None:
            rules, meta = [], {}
        else:
            chunks = [_chunk_model(chunk) for chunk in state["retrieved_chunks"]]
            try:
                rules, meta = self.extractor.extract_rules(claim, schedule, chunks,
                    verifier_feedback=state.get("verifier_feedback") if retry_count else None)
            except TypeError as exc:
                # Keep simple injected extractors from older callers usable.
                if "verifier_feedback" not in str(exc):
                    raise
                rules, meta = self.extractor.extract_rules(claim, schedule, chunks)
            meta = meta or {}
        update = {"extracted_rules": [item.model_dump(mode="json") if hasattr(item, "model_dump") else item for item in rules],
                  "llm_meta": meta, "retry_count": retry_count}
        update.update(self._record(state, "extract_rules", started, "ok", f"Extracted {len(rules)} rules"))
        return update

    def _verify_quotes(self, state: ClaimGraphState) -> dict:
        started = time.perf_counter()
        from src.models import ExtractedRule
        rules = [ExtractedRule.model_validate(item) for item in state.get("extracted_rules", [])]
        chunks = [_chunk_model(item) for item in state.get("retrieved_chunks", [])]
        verified = verify_rules(rules, chunks)
        failed = [{"rule_type": item.rule.rule_type, "source_document": item.rule.source_document,
                   "chunk_id": item.rule.chunk_id, "quote": item.rule.quote,
                   "failure_reason": item.failure_reason}
                  for item in verified if not item.verified and item.rule.applies]
        if not any(item.rule.rule_type == "deduction_order" for item in verified):
            failed.append({"rule_type": "deduction_order", "source_document": "", "chunk_id": "",
                           "quote": "", "failure_reason": "The required deduction_order rule was omitted."})
        feedback = state.get("verifier_feedback", "")
        if failed:
            feedback = "\n".join(
                (f"Required rule {item['rule_type']} was omitted. Extract it from the provided policy chunks and include an exact verbatim quote."
                 if item["failure_reason"] == "The required deduction_order rule was omitted."
                 else f"{item['rule_type']} quote for {item['source_document']} / {item['chunk_id']} failed: "
                      f"{item['failure_reason']} Attempted quote: {item['quote']!r}. Return a verbatim quote from that exact chunk.")
                for item in failed)
        update = {"verified_rules": [item.model_dump(mode="json") for item in verified],
                  "failed_quotes": failed, "verifier_feedback": feedback}
        update.update(self._record(state, "verify_quotes", started, "retryable" if failed else "ok",
                                   f"Verified {len(verified) - len(failed)}/{len(verified)} rules; {len(failed)} applicable failures"))
        return update

    @staticmethod
    def _after_verification(state: ClaimGraphState) -> str:
        if state.get("failed_quotes") and state.get("retry_count", 0) < MAX_RETRIES:
            return "retry"
        return "calculate"

    def _calculate_payout(self, state: ClaimGraphState) -> dict:
        started = time.perf_counter()
        claim = ClaimInput.model_validate(state["claim"])
        schedule = self.schedules.get(claim.schedule_id)
        from src.models import VerifiedRule
        verified = [VerifiedRule.model_validate(item) for item in state.get("verified_rules", [])]
        if schedule is None:
            input_issues = [f"Policy schedule {claim.schedule_id} was not found."]
            report = PreCheckReport(outcome="Insufficient Evidence — Cannot Determine",
                summary=f"Unknown policy schedule: {claim.schedule_id}.",
                total_claimed=round(sum(claim.itemized_expenses.values()), 2),
                estimated_insurer_payable=None, estimated_patient_payable=None,
                missing_information=[f"Policy schedule {claim.schedule_id} was not found."],
                caveats=["Educational estimate only; this is not insurer approval and does not guarantee a payout."])
        else:
            input_issues = validate_inputs(claim, schedule)
            report = evaluate_claim(claim, schedule, verified, input_issues)
        update = {"report": report.model_dump(mode="json"), "input_issues": input_issues}
        update.update(self._record(state, "calculate_payout", started, "ok", report.outcome))
        return update

    def run(self, claim: ClaimInput, policy_id: str = "policy_v1", thread_id: str | None = None):
        thread_id = thread_id or str(uuid.uuid4())
        initial: ClaimGraphState = {"claim": claim.model_dump(mode="json"), "policy_id": policy_id,
                                    "thread_id": thread_id, "retry_count": 0, "spans": [],
                                    "node_path": [], "pii_redactions": [], "retrieved_chunks": [],
                                    "extracted_rules": [], "verified_rules": [], "failed_quotes": [],
                                    "llm_meta": {}}
        result = self.graph.invoke(initial, config={"configurable": {"thread_id": thread_id}})
        report = PreCheckReport.model_validate(result["report"])
        trace = {"policy_id": policy_id, "thread_id": thread_id,
                 "node_path": result.get("node_path", []), "spans": result.get("spans", []),
                 "retry_count": result.get("retry_count", 0), "retrieved_chunks": [
                     {key: chunk.get(key) for key in ("policy_id", "source_document", "chunk_id", "page", "section", "dense_score", "bm25_score", "rrf_score") if key in chunk}
                     for chunk in result.get("retrieved_chunks", [])],
                 "pii_redactions": result.get("pii_redactions", []),
                 "injection_blocked": result.get("injection_blocked", False),
                 "injection_reasons": result.get("injection_reasons", []),
                 "failed_quotes": result.get("failed_quotes", []),
                 "verified_rules": result.get("verified_rules", []),
                 "extracted_rules": result.get("extracted_rules", []),
                 "input_issues": result.get("input_issues", []),
                 "policy_hash": result.get("policy_hash"), "llm_meta": result.get("llm_meta", {}),
                 "total_latency_ms": round(sum(span["duration_ms"] for span in result.get("spans", [])), 2),
                 "claim": result.get("claim")}
        return report, trace

    def close(self):
        self.connection.close()


def build_claim_graph(*args, **kwargs) -> ClaimGraph:
    return ClaimGraph(*args, **kwargs)

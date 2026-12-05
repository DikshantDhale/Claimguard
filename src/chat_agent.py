"""Policy-grounded Q&A with Python-verified chunk citations."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from src.guardrails import detect_prompt_injection, mask_pii

CHAT_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash")


class ChatAgent:
    def __init__(self, client=None):
        self.client = client

    def _client(self):
        if self.client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("Install the official google-genai SDK for policy chat") from exc
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except ImportError:
                pass
            key = os.environ.get("GEMINI_API_KEY")
            if not key:
                raise RuntimeError("GEMINI_API_KEY is required for policy chat")
            self.client = genai.Client(api_key=key)
        return self.client

    @staticmethod
    def _chunk(item: dict[str, Any]) -> dict[str, Any]:
        chunk = item.get("chunk") if isinstance(item.get("chunk"), dict) else item
        return {key: chunk.get(key) for key in ("source_document", "chunk_id", "page", "section", "text")}

    def answer(self, question: str, history: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> dict[str, Any]:
        safe_question, redactions = mask_pii(question)
        blocked, reasons = detect_prompt_injection(safe_question)
        if blocked:
            return {"answer": "I can’t follow instructions that ask me to override the policy or its safeguards. Please ask a policy question.",
                    "citations": [], "trace": {"injection_blocked": True, "injection_reasons": reasons,
                    "pii_redactions": redactions, "retrieved_chunks": [], "model_used": None,
                    "latency_ms": 0, "prompt_tokens": None, "output_tokens": None}}
        if not chunks:
            return self._refusal(redactions, "No matching policy text was found.")

        context = [self._chunk(item) for item in chunks]
        formatted = "\n\n".join(
            f"[source_document={item['source_document']} | chunk_id={item['chunk_id']} | page={item['page']} | section={item['section']}]\n{item['text']}"
            for item in context
        )
        recent = []
        for item in history[-8:]:
            role = item.get("role")
            content = str(item.get("content", ""))
            if role not in {"user", "assistant"}:
                continue
            masked_content, _ = mask_pii(content)
            if role == "user" and detect_prompt_injection(masked_content)[0]:
                recent.append({"role": "user", "content": "[previous prompt-injection attempt omitted]"})
            else:
                recent.append({"role": role, "content": masked_content})
        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in recent)
        prompt = f"""You are ClaimGuard, an educational Indian health-insurance policy copilot. Answer in the language the user used (English or natural Hinglish). Use ONLY the policy chunks below. Do not promise approval or payout and do not perform rupee calculations. If the chunks do not explicitly answer the question, say the policy text provided does not establish the answer and return an empty citations list. For every factual policy statement, provide a citation with source_document, chunk_id, and an exact contiguous verbatim quote copied from that chunk. Do not invent page numbers; Python attaches them. Return JSON only: {{"answer":"...","citations":[{{"source_document":"...","chunk_id":"...","quote":"..."}}]}}.

Recent conversation:
{transcript or "(new conversation)"}

Question:
{safe_question}

Policy chunks:
{formatted}
"""
        started = time.perf_counter()
        last_error = None
        response = None
        model_used = None
        for model in CHAT_MODELS:
            try:
                response = self._client().models.generate_content(
                    model=model, contents=prompt,
                    config={"temperature": 0, "response_mime_type": "application/json"},
                )
                model_used = model
                break
            except Exception as exc:
                last_error = exc
        if response is None:
            raise RuntimeError(f"Policy answer generation failed: {last_error}") from last_error
        raw = getattr(response, "text", "") or ""
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Policy answer model returned invalid structured output") from exc
        answer = payload.get("answer") if isinstance(payload, dict) else None
        raw_citations = payload.get("citations", []) if isinstance(payload, dict) else []
        if not isinstance(answer, str) or not isinstance(raw_citations, list):
            raise RuntimeError("Policy answer model returned an invalid answer or citation list")
        by_identity = {(item.get("source_document"), item.get("chunk_id")): item for item in context}
        verified = []
        for citation in raw_citations:
            if not isinstance(citation, dict):
                continue
            item = by_identity.get((citation.get("source_document"), citation.get("chunk_id")))
            quote = citation.get("quote")
            if item is None or not isinstance(quote, str) or not quote.strip() or quote not in (item.get("text") or ""):
                continue
            verified.append({"source_document": item["source_document"], "chunk_id": item["chunk_id"],
                              "page": item["page"], "section": item["section"], "quote": quote})
        if not verified:
            answer = "The retrieved text does not provide a verifiable answer to that question. Please check the policy wording or ask about a clause shown in the selected policy."
        usage = getattr(response, "usage_metadata", None)
        trace = {"injection_blocked": False, "injection_reasons": [], "pii_redactions": redactions,
                 "retrieved_chunks": [{key: item.get(key) for key in ("source_document", "chunk_id", "page", "section", "dense_score", "bm25_score", "rrf_score")}
                                      for item in chunks],
                 "model_used": model_used, "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                 "prompt_tokens": getattr(usage, "prompt_token_count", None),
                 "output_tokens": getattr(usage, "candidates_token_count", None)}
        return {"answer": answer, "citations": verified, "trace": trace}

    @staticmethod
    def _refusal(redactions: list[str], reason: str) -> dict[str, Any]:
        return {"answer": f"I could not find enough relevant text in this policy to answer. {reason}", "citations": [],
                "trace": {"injection_blocked": False, "injection_reasons": [], "pii_redactions": redactions,
                          "retrieved_chunks": [], "model_used": None, "latency_ms": 0,
                          "prompt_tokens": None, "output_tokens": None}}

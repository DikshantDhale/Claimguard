import json
import os
import time
from typing import Any

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from src.chunker import PolicyChunk
from src.models import ClaimInput, ExtractedRule, PolicySchedule


FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def _status_code(error: Exception) -> int | None:
    for name in ("status_code", "code", "status"):
        value = getattr(error, name, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None


def _is_transient_api_error(error: Exception) -> bool:
    if _status_code(error) not in (429, 503):
        return False
    if genai is None:
        return False
    errors = getattr(genai, "errors", None)
    api_error = getattr(errors, "APIError", None)
    server_error = getattr(errors, "ServerError", None)
    error_types = tuple(item for item in (api_error, server_error) if isinstance(item, type))
    return not error_types or isinstance(error, error_types)


class GeminiRuleExtractor:
    def __init__(self):
        if genai is None or types is None or load_dotenv is None:
            raise ImportError("Install google-genai and python-dotenv to extract policy rules")
        load_dotenv()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    @staticmethod
    def _prompt(claim: ClaimInput, schedule: PolicySchedule, chunks: list[PolicyChunk]) -> str:
        formatted_chunks = "\n\n".join(
            f"[source_document={chunk.source_document} | chunk_id={chunk.chunk_id} | "
            f"page={chunk.page} | section={chunk.section}]\n{chunk.text}"
            for chunk in chunks
        )
        return f"""You extract structured policy rules for a deterministic claim pre-check.

Read ONLY the provided policy chunks. Return one JSON object with the shape {{"rules": [...]}}. Each rule must match the ExtractedRule fields: rule_type, applies, value, unit, affected_categories, exempt_categories, conditions, exceptions, source_document, chunk_id, quote.

Rules:
1. Extract only rules applicable to this claim, using rule_type values waiting_period, permanent_exclusion, non_payable, room_rent_rule, sublimit, or deductible_copay. Also extract the deduction_order rule whenever its wording is present in the chunks. Its value must be exactly this six-item list, in order: ["non_payables", "room_rent", "sublimit", "deductible", "copay", "sum_insured_cap"].
2. Every quote MUST be copied character-for-character verbatim from inside that exact chunk_id. Do not use ellipses, paraphrase, or merge text across chunks. Return the matching source_document and chunk_id for every quote.
3. Never calculate rupees, percentages, dates, or claim amounts. Never decide whether evidence is sufficient. Extract policy wording and values only.
4. Use applies=true when the quoted policy rule applies to this claim context; otherwise omit the rule. Use conditions and exceptions to preserve the policy's scope and carve-outs. Do not infer facts absent from the claim or chunks.
5. Output valid JSON only, with no Markdown fences or extra text.

Claim context (for applicability only):
{claim.model_dump_json()}

Policy schedule context (for applicability only):
{schedule.model_dump_json()}

Provided policy chunks:
{formatted_chunks}
"""

    def extract_rules(
        self,
        claim: ClaimInput,
        schedule: PolicySchedule,
        chunks: list[PolicyChunk],
    ) -> tuple[list[ExtractedRule], dict]:
        prompt = self._prompt(claim, schedule, chunks)
        config = types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json")
        last_error: Exception | None = None
        extraction_started = time.perf_counter()
        for index, model in enumerate(FALLBACK_MODELS):
            try:
                response = self.client.models.generate_content(model=model, contents=prompt, config=config)
                latency_ms = round((time.perf_counter() - extraction_started) * 1000, 2)
                raw_text = getattr(response, "text", None) or ""
                rules: list[ExtractedRule] = []
                parse_error = None
                item_errors: list[str] = []
                try:
                    payload = json.loads(raw_text)
                    if not isinstance(payload, dict) or not isinstance(payload.get("rules"), list):
                        raise ValueError('response must be an object containing a "rules" list')
                    for item in payload["rules"]:
                        if not isinstance(item, dict):
                            continue
                        item = dict(item)
                        for field in ("affected_categories", "exempt_categories", "conditions", "exceptions"):
                            value = item.get(field)
                            if value is None:
                                item[field] = []
                            elif isinstance(value, str):
                                item[field] = [value]
                        try:
                            rules.append(ExtractedRule.model_validate(item))
                        except Exception as error:
                            item_errors.append(str(error))
                            continue
                except (json.JSONDecodeError, ValueError) as error:
                    parse_error = str(error)

                usage = getattr(response, "usage_metadata", None)
                metadata: dict[str, Any] = {
                    "model_used": model,
                    "latency_ms": latency_ms,
                    "prompt_tokens": getattr(usage, "prompt_token_count", None),
                    "output_tokens": getattr(usage, "candidates_token_count", None),
                }
                if parse_error:
                    metadata["parse_error"] = parse_error
                if item_errors:
                    metadata["invalid_items"] = item_errors[:5]
                return rules, metadata
            except Exception as error:
                if not _is_transient_api_error(error) or index == len(FALLBACK_MODELS) - 1:
                    raise
                last_error = error
                time.sleep(1)

        if last_error is not None:
            raise last_error
        return [], {"model_used": None, "latency_ms": 0, "prompt_tokens": None, "output_tokens": None}

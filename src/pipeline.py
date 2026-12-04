import json
import time

from src.calculator import evaluate_claim
from src.extractor import GeminiRuleExtractor
from src.models import ClaimInput, PolicySchedule, PreCheckReport
from src.retriever import HybridPolicyRetriever
from src.verifier import validate_inputs, verify_rules


def load_schedules(path: str = "data/schedules.json") -> dict[str, PolicySchedule]:
    with open(path, "r", encoding="utf-8") as schedules_file:
        raw_schedules = json.load(schedules_file)
    return {
        schedule_id: PolicySchedule(schedule_id=schedule_id, **values)
        for schedule_id, values in raw_schedules.items()
    }


class ClaimGuardPipeline:
    def __init__(
        self,
        schedules_path: str = "data/schedules.json",
        policy_path: str = "data/policy_v1.md",
        cache_path: str = "data/embeddings_cache.npz",
    ):
        self.schedules = load_schedules(schedules_path)
        self.retriever = HybridPolicyRetriever(policy_path, cache_path)
        self.extractor = GeminiRuleExtractor()

    def run(self, claim: ClaimInput) -> tuple[PreCheckReport, dict]:
        started = time.perf_counter()
        schedule = self.schedules.get(claim.schedule_id)
        if schedule is None:
            total = round(sum(claim.itemized_expenses.values()), 2)
            report = PreCheckReport(
                outcome="Insufficient Evidence — Cannot Determine",
                summary=f"Unknown policy schedule: {claim.schedule_id}.",
                total_claimed=total,
                estimated_insurer_payable=None,
                estimated_patient_payable=None,
                missing_information=[f"Policy schedule {claim.schedule_id} was not found."],
                caveats=["Educational estimate only; this is not insurer approval and does not guarantee a payout."],
            )
            return report, {
                "policy_hash": self.retriever.policy_hash,
                "schedule_id": claim.schedule_id,
                "schedule": None,
                "claim": claim.model_dump(mode="json"),
                "retrieved_chunk_ids": [],
                "extracted_rules": [],
                "verified_rules": [],
                "outcome": report.outcome,
                "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "llm_meta": {},
            }

        input_issues = validate_inputs(claim, schedule)
        retrieved_chunks = self.retriever.retrieve_for_claim(
            claim.treatment, list(claim.itemized_expenses.keys()), schedule.endorsements
        )
        extracted_rules, llm_meta = self.extractor.extract_rules(claim, schedule, retrieved_chunks)
        verified_rules = verify_rules(extracted_rules, retrieved_chunks)
        report = evaluate_claim(claim, schedule, verified_rules, input_issues)
        audit_trace = {
            "policy_hash": self.retriever.policy_hash,
            "schedule_id": claim.schedule_id,
            "schedule": schedule.model_dump(mode="json"),
            "claim": claim.model_dump(mode="json"),
            "retrieved_chunk_ids": [chunk.chunk_id for chunk in retrieved_chunks],
            "extracted_rules": [rule.model_dump(mode="json") for rule in extracted_rules],
            "verified_rules": [rule.model_dump(mode="json") for rule in verified_rules],
            "outcome": report.outcome,
            "total_latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "llm_meta": llm_meta,
        }
        return report, audit_trace

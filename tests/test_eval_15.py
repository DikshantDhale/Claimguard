"""Deterministic, no-network evaluation suite for the ClaimGuard policy core."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import pytest

# Make both `pytest tests/test_eval_15.py` and `python tests/test_eval_15.py`
# resolve the project package from the repository root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.calculator import evaluate_claim
from src.chunker import PolicyChunk, load_and_chunk_policy
from src.models import DEDUCTION_ORDER, ClaimInput, ExtractedRule, PolicySchedule
from src.verifier import validate_inputs, verify_rules


POLICY_PATH = ROOT / "data" / "policy_v1.md"
POLICY_SOURCE = "policy_v1"
BLOCKER = "Policy Blocker Identified (Waiting Period / Exclusion)"
INSUFFICIENT = "Insufficient Evidence — Cannot Determine"
ESTIMATE = "Pre-Check Estimate (Policy Deductions Apply)"
CLEAR = "Pre-Check Clear (No Policy Blockers Found)"

# Every quote below is copied verbatim from data/policy_v1.md. Case 15 changes
# one word intentionally to exercise exact, chunk-level quote rejection.
Q_DEDUCTION_ORDER = "For an eligible claim, deductions must be applied in exactly this order:"
Q_INITIAL_WAIT = "The initial waiting period is 30 calendar days from the policy start date."
Q_SPECIFIC_WAIT = "A specific waiting period of 24 calendar months applies to treatment for Cataract, Hernia, Kidney Stones, Gallbladder Stones, and Joint Replacement."
Q_PED_WAIT = "A PED waiting period of 36 calendar months applies to declared pre-existing conditions and their direct complications."
Q_EXCLUSION = "The following treatments and events are permanently excluded: cosmetic or aesthetic surgery unless medically necessary because of an Accidental Injury;"
Q_SUBLIMIT = "The eligible amount for Cataract surgery is capped at INR 40,000 per Hospitalization."
Q_ROOM_RATIO = "When actual room rent is greater than the entitled limit, the proportionate ratio is `entitled_room_rent / actual_room_rent`. This ratio applies only to the `room` and `surgery_doctor` categories."
Q_CONSUMABLES = "Items in the `consumables` category, including gloves, syringes, and personal protective equipment (PPE) kits, are 100% non-payable by default."


@dataclass(frozen=True)
class EvalCase:
    name: str
    claim: dict[str, Any]
    schedule: dict[str, Any]
    rules: tuple[dict[str, Any], ...]
    expected_outcome: str
    expected_payable: float | None
    expected_verified: bool = True


def _rule(rule_type: str, quote: str, *, value: Any = None, applies: bool = True,
          conditions: tuple[str, ...] = (), exceptions: tuple[str, ...] = (),
          chunk_quote: str | None = None) -> dict[str, Any]:
    return {
        "rule_type": rule_type,
        "applies": applies,
        "value": value,
        "conditions": list(conditions),
        "exceptions": list(exceptions),
        "quote": quote,
        "chunk_quote": chunk_quote or quote,
    }


_ORDER = _rule("deduction_order", Q_DEDUCTION_ORDER, value=DEDUCTION_ORDER)
_SPECIFIC_WAIT = _rule("waiting_period", Q_SPECIFIC_WAIT, value=24)
_PED_WAIT = _rule("waiting_period", Q_PED_WAIT, value=36)
_SUBLIMIT = _rule("sublimit", Q_SUBLIMIT, value=40000, conditions=("cataract",))

EVAL_CASES = [
    EvalCase("cataract_specific_wait", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Cataract surgery", "admission_date": "2025-12-31",
        "daily_room_rent": 4000, "itemized_expenses": {"surgery_doctor": 80000},
    }, {}, (_ORDER, _SPECIFIC_WAIT), BLOCKER, 0.0),
    EvalCase("hernia_specific_wait", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Hernia repair", "admission_date": "2025-12-31",
        "daily_room_rent": 4000, "itemized_expenses": {"surgery_doctor": 90000},
    }, {}, (_ORDER, _SPECIFIC_WAIT), BLOCKER, 0.0),
    EvalCase("ped_wait", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Diabetes complications", "admission_date": "2026-12-31",
        "is_pre_existing": True, "daily_room_rent": 4000, "itemized_expenses": {"diagnostics": 30000},
    }, {}, (_ORDER, _PED_WAIT), BLOCKER, 0.0),
    EvalCase("cosmetic_exclusion", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Cosmetic surgery", "admission_date": "2025-02-01",
        "daily_room_rent": 4000, "itemized_expenses": {"surgery_doctor": 120000},
    }, {}, (_ORDER, _rule("permanent_exclusion", Q_EXCLUSION, conditions=("cosmetic",), exceptions=("Accidental Injury",))), BLOCKER, 0.0),
    EvalCase("accident_initial_wait_waived", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Accidental fracture repair", "admission_date": "2024-01-20",
        "is_accident": True, "daily_room_rent": 4000,
        "itemized_expenses": {"room": 12000, "surgery_doctor": 28000},
    }, {}, (_ORDER, _rule("waiting_period", Q_INITIAL_WAIT, value=30)), ESTIMATE, 36000.0),
    EvalCase("cataract_after_wait_room_sublimit_copay", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Cataract surgery", "admission_date": "2026-01-01",
        "daily_room_rent": 10000,
        "itemized_expenses": {"room": 20000, "surgery_doctor": 60000, "diagnostics": 10000, "pharmacy": 10000},
    }, {}, (_ORDER, _SPECIFIC_WAIT, _SUBLIMIT), ESTIMATE, 36000.0),
    EvalCase("room_proration_exempts_diagnostics_pharmacy", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Appendectomy", "admission_date": "2025-02-01",
        "daily_room_rent": 10000,
        "itemized_expenses": {"room": 10000, "surgery_doctor": 10000, "diagnostics": 10000, "pharmacy": 10000},
    }, {}, (_ORDER, _rule("room_rent_rule", Q_ROOM_RATIO, value=1)), ESTIMATE, 27000.0),
    EvalCase("senior_waivers_and_deductions", {
        "schedule_id": "SCH-SENIOR-5L-WAIVER", "treatment": "Pneumonia hospitalization", "admission_date": "2025-01-01",
        "daily_room_rent": 18000,
        "itemized_expenses": {"room": 60000, "surgery_doctor": 100000, "diagnostics": 30000,
                              "pharmacy": 20000, "consumables": 10000},
    }, {}, (_ORDER, _rule("non_payable", Q_CONSUMABLES, value=100)), ESTIMATE, 168000.0),
    EvalCase("sum_insured_cap", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Major surgery", "admission_date": "2025-02-01",
        "daily_room_rent": 4000, "itemized_expenses": {"surgery_doctor": 800000},
    }, {}, (_ORDER,), ESTIMATE, 500000.0),
    EvalCase("new_schedule_clear", {
        "schedule_id": "SCH-NEW-3L", "treatment": "Minor procedure", "admission_date": "2026-07-02",
        "daily_room_rent": 2000, "itemized_expenses": {"room": 2000, "surgery_doctor": 3000, "diagnostics": 1000},
    }, {}, (_ORDER,), CLEAR, 6000.0),
    EvalCase("missing_admission_date", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Appendectomy", "daily_room_rent": 4000,
        "itemized_expenses": {"surgery_doctor": 30000},
    }, {}, (_ORDER,), INSUFFICIENT, None),
    EvalCase("renewal_not_confirmed", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Cataract surgery", "admission_date": "2025-01-01",
        "daily_room_rent": 4000, "itemized_expenses": {"surgery_doctor": 30000},
    }, {"continuous_renewal": False}, (_ORDER, _SPECIFIC_WAIT), INSUFFICIENT, None),
    EvalCase("unsupported_category", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Appendectomy", "admission_date": "2025-02-01",
        "daily_room_rent": 4000, "itemized_expenses": {"ambulance": 5000},
    }, {}, (_ORDER,), INSUFFICIENT, None),
    EvalCase("negative_bill_amount", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Appendectomy", "admission_date": "2025-02-01",
        "daily_room_rent": 4000, "itemized_expenses": {"pharmacy": -500},
    }, {}, (_ORDER,), INSUFFICIENT, None),
    EvalCase("tampered_quote_rejected", {
        "schedule_id": "SCH-STANDARD-5L", "treatment": "Appendectomy", "admission_date": "2025-02-01",
        "daily_room_rent": 4000, "itemized_expenses": {"pharmacy": 5000},
    }, {}, (_ORDER, _rule("room_rent_rule", Q_ROOM_RATIO.replace("proportionate ratio", "proportionate amount"), value=1, chunk_quote=Q_ROOM_RATIO)), INSUFFICIENT, None, False),
]


def _policy_chunks() -> list[PolicyChunk]:
    chunks, _ = load_and_chunk_policy(str(POLICY_PATH), source_document=POLICY_SOURCE)
    return chunks


def _build_rules(case: EvalCase, chunks: list[PolicyChunk]) -> list[ExtractedRule]:
    built: list[ExtractedRule] = []
    for rule_data in case.rules:
        matches = [chunk for chunk in chunks if rule_data["chunk_quote"] in chunk.text]
        assert len(matches) == 1, f"Quote must occur in exactly one policy chunk for {case.name}: {rule_data['quote']}"
        chunk = matches[0]
        built.append(ExtractedRule(
            rule_type=rule_data["rule_type"], applies=rule_data["applies"], value=rule_data["value"],
            conditions=rule_data["conditions"], exceptions=rule_data["exceptions"],
            source_document=chunk.source_document, chunk_id=chunk.chunk_id, quote=rule_data["quote"],
        ))
    return built


def run_case(case: EvalCase):
    chunks = _policy_chunks()
    schedules = json.loads((ROOT / "data" / "schedules.json").read_text(encoding="utf-8"))
    schedule_data = {**schedules[case.claim["schedule_id"]], **case.schedule}
    schedule_data["schedule_id"] = case.claim["schedule_id"]
    schedule = PolicySchedule.model_validate(schedule_data)
    claim = ClaimInput.model_validate(case.claim)
    extracted_rules = _build_rules(case, chunks)
    verified_rules = verify_rules(extracted_rules, chunks)
    report = evaluate_claim(claim, schedule, verified_rules, validate_inputs(claim, schedule))
    return report, verified_rules


def _verification_matches(case: EvalCase, verified_rules: list[Any]) -> bool:
    if case.expected_verified:
        return all(rule.verified for rule in verified_rules)
    return (
        any(not rule.verified for rule in verified_rules)
        and any(rule.rule.rule_type == "deduction_order" and rule.verified for rule in verified_rules)
    )


@pytest.mark.parametrize("eval_case", EVAL_CASES, ids=lambda case: case.name)
def test_eval_15_suite(eval_case: EvalCase) -> None:
    report, verified_rules = run_case(eval_case)
    assert report.outcome == eval_case.expected_outcome
    if eval_case.expected_payable is None:
        assert report.estimated_insurer_payable is None
    else:
        assert report.estimated_insurer_payable == pytest.approx(eval_case.expected_payable, abs=0.0)

    assert _verification_matches(eval_case, verified_rules)
    if eval_case.expected_verified:
        assert all(rule.page is not None and rule.section is not None for rule in verified_rules)
    else:
        assert any(rule.failure_reason == "The quoted evidence does not appear verbatim in the identified chunk."
                   for rule in verified_rules if not rule.verified)
        assert report.outcome == INSUFFICIENT


def main() -> int:
    results: list[tuple[str, bool, str]] = []
    for case in EVAL_CASES:
        try:
            report, verified = run_case(case)
            passed = (
                report.outcome == case.expected_outcome
                and report.estimated_insurer_payable == case.expected_payable
                and _verification_matches(case, verified)
            )
            detail = report.outcome
            if report.estimated_insurer_payable is not None:
                detail += f" | payable ₹{report.estimated_insurer_payable:,.2f}"
        except Exception as exc:  # Keep the CLI summary useful even if one case breaks.
            passed = False
            detail = f"ERROR: {exc}"
        results.append((case.name, passed, detail))

    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
    passed_count = sum(passed for _, passed, _ in results)
    print(f"\n{passed_count}/{len(results)} passed ({100.0 * passed_count / len(results):.1f}%)")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

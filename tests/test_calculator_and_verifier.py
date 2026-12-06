from datetime import date

import pytest

from src.calculator import add_calendar_months, evaluate_claim
from src.chunker import PolicyChunk
from src.models import DEDUCTION_ORDER, ClaimInput, ExtractedRule, PolicySchedule, VerifiedRule
from src.verifier import check_sufficiency, validate_inputs, verify_rules


def schedule(**overrides):
    values = dict(
        schedule_id="test", sum_insured=100_000, policy_start_date="2020-01-31",
        continuous_renewal=True, room_rent_limit_pct=5, deductible=0,
        copay_pct=0, endorsements=[],
    )
    values.update(overrides)
    return PolicySchedule(**values)


def claim(**overrides):
    values = dict(
        schedule_id="test", treatment="general treatment", admission_date="2024-01-01",
        itemized_expenses={"diagnostics": 10_000},
    )
    values.update(overrides)
    return ClaimInput(**values)


def rule(kind="deduction_order", value=None, *, quote="verified wording", conditions=None, exceptions=None, applies=True):
    return ExtractedRule(
        rule_type=kind, applies=applies, value=DEDUCTION_ORDER if value is None and kind == "deduction_order" else value,
        conditions=conditions or [], exceptions=exceptions or [], source_document="policy_v1",
        chunk_id="p7", quote=quote,
    )


def verified(item, *, okay=True):
    return VerifiedRule(rule=item, verified=okay, page=7 if okay else None, section="Section 7" if okay else None,
                        failure_reason=None if okay else "bad quote")


def rules(*items):
    return [verified(item) for item in items]


def test_quote_verifier_requires_exact_quote_in_exact_chunk_identity():
    chunk = PolicyChunk("p7", "policy_v1", 7, "Section 7", "prefix exact policy quote suffix")
    good = rule(quote="exact policy quote")
    assert verify_rules([good], [chunk])[0].verified
    assert verify_rules([rule(quote="Exact policy quote")], [chunk])[0].verified is False
    assert verify_rules([rule(quote="exact policy quote",)], [PolicyChunk("other", "policy_v1", 7, "Section 7", chunk.text)])[0].verified is False
    wrong_source = good.model_copy(update={"source_document": "schedule"})
    rejected = verify_rules([wrong_source], [chunk])[0]
    assert not rejected.verified
    assert rejected.page is None and rejected.failure_reason


def test_calendar_month_clamping_and_waiting_period_boundary():
    assert add_calendar_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_calendar_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
    wp = rule("waiting_period", 24, conditions=["Cataract"])
    verified_rules = rules(rule(), wp)
    day_before = evaluate_claim(claim(treatment="Cataract", admission_date="2022-01-30"), schedule(), verified_rules, [])
    anniversary = evaluate_claim(claim(treatment="Cataract", admission_date="2022-01-31"), schedule(), verified_rules, [])
    assert day_before.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert day_before.estimated_insurer_payable == 0
    assert anniversary.outcome == "Pre-Check Clear (No Policy Blockers Found)"


def test_waiting_period_requires_continuous_renewal_confirmation():
    result = evaluate_claim(
        claim(treatment="Cataract", admission_date="2021-01-01"),
        schedule(continuous_renewal=False), rules(rule(), rule("waiting_period", 24, conditions=["Cataract"])), [],
    )
    assert result.outcome == "Insufficient Evidence — Cannot Determine"
    assert result.estimated_insurer_payable is None


def test_pre_existing_disease_waiting_period_uses_36_calendar_months():
    wp = rule("waiting_period", 36, conditions=["Pre-Existing Disease"])
    before = evaluate_claim(
        claim(treatment="Diabetes complications", admission_date="2023-01-30", is_pre_existing=True),
        schedule(), rules(rule(), wp), [],
    )
    anniversary = evaluate_claim(
        claim(treatment="Diabetes complications", admission_date="2023-01-31", is_pre_existing=True),
        schedule(), rules(rule(), wp), [],
    )
    not_established = evaluate_claim(
        claim(treatment="Diabetes complications", admission_date="2023-01-30", is_pre_existing=False),
        schedule(), rules(rule(), wp), [],
    )
    assert before.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert anniversary.outcome == "Pre-Check Clear (No Policy Blockers Found)"
    assert not_established.outcome == "Pre-Check Clear (No Policy Blockers Found)"


def test_waiting_period_duration_can_be_parsed_from_verified_quote():
    waiting = rule("waiting_period", "36 calendar months", quote="A PED waiting period of 36 calendar months applies.",
                   conditions=["Diabetes"])
    c = claim(treatment="Diabetes treatment", admission_date="2026-06-01", is_pre_existing=True)
    report = evaluate_claim(c, schedule(policy_start_date="2024-01-01"), rules(rule(), waiting), [])
    assert report.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert report.estimated_insurer_payable == 0


def test_initial_waiting_period_is_waived_for_accident():
    wp = rule("waiting_period", 30, conditions=["initial waiting period"])
    nonaccident = evaluate_claim(claim(admission_date="2020-02-01"), schedule(), rules(rule(), wp), [])
    accident = evaluate_claim(claim(admission_date="2020-02-01", is_accident=True), schedule(), rules(rule(), wp), [])
    assert nonaccident.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert accident.outcome == "Pre-Check Clear (No Policy Blockers Found)"


def test_permanent_exclusion_and_accidental_exception():
    exclusion = rule("permanent_exclusion", "cosmetic surgery", conditions=["cosmetic surgery"],
                     exceptions=["unless medically necessary because of an Accidental Injury"])
    blocked = evaluate_claim(claim(treatment="cosmetic surgery"), schedule(), rules(rule(), exclusion), [])
    accident = evaluate_claim(claim(treatment="cosmetic surgery", is_accident=True), schedule(), rules(rule(), exclusion), [])
    assert blocked.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert accident.outcome == "Pre-Check Clear (No Policy Blockers Found)"


def test_consumables_are_nonpayable_unless_endorsed():
    c = claim(itemized_expenses={"diagnostics": 10_000, "consumables": 2_000})
    ordinary = evaluate_claim(c, schedule(), rules(rule()), [])
    covered = evaluate_claim(c, schedule(endorsements=["consumables_cover"]), rules(rule()), [])
    assert ordinary.calculation_steps[0].deduction == 2_000
    assert ordinary.estimated_insurer_payable == 10_000
    assert covered.calculation_steps[0].deduction == 0
    assert covered.estimated_insurer_payable == 12_000


def test_room_rent_proration_only_affects_room_and_surgery_doctor_and_waiver():
    c = claim(daily_room_rent=10_000, itemized_expenses={
        "room": 10_000, "surgery_doctor": 10_000, "diagnostics": 5_000, "pharmacy": 5_000,
    })
    result = evaluate_claim(c, schedule(), rules(rule()), [])
    # 5,000 / 10,000 ratio: only the first two categories lose 10,000 in total.
    assert result.calculation_steps[1].deduction == 10_000
    assert result.estimated_insurer_payable == 20_000
    waiver = evaluate_claim(c, schedule(endorsements=["room_rent_waiver"]), rules(rule()), [])
    assert waiver.calculation_steps[1].deduction == 0
    assert waiver.estimated_insurer_payable == 30_000


def test_exact_six_step_deduction_order_and_rupee_values():
    c = claim(
        daily_room_rent=10_000,
        itemized_expenses={"room": 10_000, "surgery_doctor": 10_000, "diagnostics": 200_000,
                           "pharmacy": 5_000, "consumables": 2_000},
    )
    s = schedule(sum_insured=20_000, room_rent_limit_pct=5, deductible=2_000, copay_pct=25)
    sublimit = rule("sublimit", 180_000, conditions=["general treatment"])
    report = evaluate_claim(c, s, rules(rule(), sublimit), [])
    assert [step.step_name for step in report.calculation_steps] == DEDUCTION_ORDER
    assert [step.deduction for step in report.calculation_steps] == [2_000, 18_000, 27_000, 2_000, 44_500, 113_500]
    assert [step.amount_after for step in report.calculation_steps] == [225_000, 207_000, 180_000, 178_000, 133_500, 20_000]
    assert report.total_claimed == 227_000
    assert report.estimated_insurer_payable == 20_000
    assert report.estimated_patient_payable == 207_000
    assert report.outcome == "Pre-Check Estimate (Policy Deductions Apply)"
    assert report.caveats and "Educational estimate only" in report.caveats[0]


def test_unsupported_category_is_insufficient():
    c = claim(itemized_expenses={"diagnostics": 1_000, "ambulance": 3_000})
    issues = validate_inputs(c, schedule())
    assert any("Unsupported bill category: ambulance" in issue for issue in issues)
    report = evaluate_claim(c, schedule(), rules(rule()), issues)
    assert report.outcome == "Insufficient Evidence — Cannot Determine"
    assert report.estimated_insurer_payable is None


def test_sufficiency_rejects_unverified_and_wrong_deduction_order():
    assert check_sufficiency([], rules(rule()))[0]
    assert not check_sufficiency([], [verified(rule(), okay=False)])[0]
    wrong = rule(value=["copay", "deductible"])
    okay, reasons = check_sufficiency([], rules(wrong))
    assert not okay and any("matching the required order" in reason for reason in reasons)


def test_schedule_deductible_and_copay_override_conflicting_base_extractions():
    base_deductible = rule("deductible_copay", 10_000, quote="Base deductible is 10000.")
    base_copay = rule("deductible_copay", 25, quote="Base co-payment is 25%.")
    c = claim(itemized_expenses={"diagnostics": 20_000})
    s = schedule(deductible=0, copay_pct=10)
    report = evaluate_claim(c, s, rules(rule(), base_deductible, base_copay), [])
    assert report.outcome == "Pre-Check Estimate (Policy Deductions Apply)"
    assert report.estimated_insurer_payable == 18_000


def test_negative_amounts_and_missing_room_rent_are_reported():
    c = claim(daily_room_rent=None, itemized_expenses={"room": 2000, "pharmacy": -1})
    issues = validate_inputs(c, schedule())
    assert any("Daily room rent is required" in issue for issue in issues)
    assert any("cannot be negative" in issue for issue in issues)

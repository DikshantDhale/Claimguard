import calendar
import re
from datetime import date

from src.models import (
    DEDUCTION_ORDER,
    ClaimInput,
    CalculationStep,
    PolicySchedule,
    PreCheckReport,
    VerifiedRule,
)
from src.verifier import check_sufficiency


DISCLAIMER = "Educational estimate only; this is not insurer approval and does not guarantee a payout."


def add_calendar_months(start_date: date, months: int) -> date:
    month_index = start_date.month - 1 + months
    year = start_date.year + month_index // 12
    month = month_index % 12 + 1
    day = min(start_date.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def _date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _waiting_period_duration(rule: VerifiedRule) -> int | None:
    """Read a supported duration from the extracted value or verified quote."""
    value = rule.rule.value
    try:
        return int(value)
    except (TypeError, ValueError):
        pass

    candidates = [str(value)] if value is not None else []
    candidates.append(rule.rule.quote)
    duration_pattern = re.compile(r"\b(\d+)\s+(?:calendar\s+)?(days?|months?)\b", re.IGNORECASE)
    for candidate in candidates:
        matches = duration_pattern.findall(candidate)
        # Only interpret a quote if it contains one explicit duration. Multiple
        # periods need structured extraction rather than guessing which applies.
        if len(matches) == 1:
            amount, unit = matches[0]
            amount = int(amount)
            unit = unit.lower()
            if unit.startswith("day") and amount == 30:
                return 30
            if unit.startswith("month") and amount in (24, 36):
                return amount
    return None


def _text(rule: VerifiedRule) -> str:
    value = rule.rule.value
    parts = [str(value)] if value is not None else []
    parts.extend(rule.rule.conditions)
    parts.extend(rule.rule.exceptions)
    return " ".join(parts).lower()


def _relevant(rule: VerifiedRule, treatment: str) -> bool:
    if not rule.verified:
        return False
    text = _text(rule)
    if not rule.rule.conditions and not rule.rule.exceptions:
        return True
    treatment = treatment.lower()
    # Match the full treatment phrase when it occurs, and support common rule labels.
    terms = [term.strip(" .,:;()") for term in text.split("\n") if term.strip()]
    specific_terms = [term for term in ("cosmetic", "aesthetic", "dental", "experimental", "investigational", "self-inflicted", "adventure sports", "cataract", "hernia", "kidney stones", "gallbladder stones", "joint replacement", "robotic") if term in text]
    if not specific_terms:
        return True
    return treatment in text or any(term in treatment for term in specific_terms) or any(treatment in term for term in specific_terms)


def _report(outcome: str, summary: str, total: float, rules: list[VerifiedRule], *, payable: float | None = None,
            patient: float | None = None, steps: list[CalculationStep] | None = None,
            missing: list[str] | None = None, blockers: list[str] | None = None) -> PreCheckReport:
    return PreCheckReport(
        outcome=outcome,
        summary=summary,
        total_claimed=round(total, 2),
        estimated_insurer_payable=payable,
        estimated_patient_payable=patient,
        calculation_steps=steps or [],
        verified_rules=rules,
        missing_information=missing or [],
        blockers=blockers or [],
        caveats=[DISCLAIMER],
    )


def _applicable_sublimit(rules: list[VerifiedRule], treatment: str) -> float | None:
    candidates = []
    for item in rules:
        if item.rule.rule_type != "sublimit" or not _relevant(item, treatment):
            continue
        try:
            candidates.append(float(item.rule.value))
        except (TypeError, ValueError):
            continue
    return min(candidates) if candidates else None


def _source_rank(source_document: str, schedule: PolicySchedule) -> int:
    source = source_document.lower()
    if "endorsement" in source or "add-on" in source or any(
        endorsement.lower() in source for endorsement in schedule.endorsements if endorsement
    ):
        return 3
    if "schedule" in source or schedule.schedule_id.lower() in source:
        return 2
    return 1


def _apply_precedence(
    rules: list[VerifiedRule], schedule: PolicySchedule
) -> tuple[list[VerifiedRule], list[str]]:
    """Keep the highest-precedence rule for each explicitly matching scope."""
    grouped: dict[tuple[str, tuple[str, ...]], list[VerifiedRule]] = {}
    for item in rules:
        scope = (item.rule.rule_type, tuple(sorted(value.lower().strip() for value in item.rule.conditions)))
        grouped.setdefault(scope, []).append(item)
    effective: list[VerifiedRule] = []
    conflicts: list[str] = []
    for (rule_type, _), candidates in grouped.items():
        if rule_type == "deductible_copay":
            # Deductible and co-payment are supplied as explicit schedule
            # fields and the calculator reads those values directly below.
            # Base-policy extractions can describe both general and special
            # cases, so they must not create a false conflict or supersede the
            # schedule's authoritative amounts.
            effective.extend(candidates)
            continue
        rank = max(_source_rank(item.rule.source_document, schedule) for item in candidates)
        top = [item for item in candidates if _source_rank(item.rule.source_document, schedule) == rank]
        signatures = {(item.rule.applies, str(item.rule.value), item.rule.unit) for item in top}
        if len(signatures) > 1:
            conflicts.append(f"Conflicting same-level {rule_type} rules apply; precedence cannot resolve them.")
        effective.extend(top)
    return effective, conflicts


def evaluate_claim(
    claim: ClaimInput,
    schedule: PolicySchedule,
    verified_rules: list[VerifiedRule],
    input_issues: list[str],
) -> PreCheckReport:
    total = sum(claim.itemized_expenses.values())
    missing: list[str] = []
    blockers: list[str] = []
    effective_rules, precedence_conflicts = _apply_precedence(verified_rules, schedule)

    # A verified, decisive permanent exclusion takes precedence over all other outcomes.
    for item in effective_rules:
        if item.rule.rule_type != "permanent_exclusion" or not _relevant(item, claim.treatment):
            continue
        text = _text(item)
        accidental_exception = any("accident" in entry.lower() for entry in item.rule.exceptions)
        excluded_on_accident = not (claim.is_accident and accidental_exception)
        if excluded_on_accident:
            blockers.append(f"Verified permanent exclusion applies to {claim.treatment}.")

    start = _date(schedule.policy_start_date)
    admission = _date(claim.admission_date)
    # Applicability is decided here from the verified policy wording and claim
    # facts. The extractor's applies flag is informational, never authoritative.
    waiting_rules = [item for item in effective_rules if item.rule.rule_type == "waiting_period" and item.verified]
    if waiting_rules:
        if admission is None or start is None or schedule.continuous_renewal is not True:
            missing.append("Waiting-period eligibility requires valid policy and admission dates and confirmed continuous renewal.")
        else:
            for item in waiting_rules:
                months = _waiting_period_duration(item)
                if months is None:
                    # A verified quote without a usable duration cannot prove
                    # that the waiting period has or has not been served.
                    if _relevant(item, claim.treatment):
                        missing.append("A relevant verified waiting-period rule has no usable duration.")
                    continue
                if months == 30:  # initial period is days, represented by its policy text/value
                    if claim.is_accident:
                        continue
                    end = start.fromordinal(start.toordinal() + 30)
                    if admission < end:
                        blockers.append("Verified 30-day initial waiting period has not ended.")
                elif months == 24:
                    if not _relevant(item, claim.treatment):
                        continue
                    if admission < add_calendar_months(start, 24):
                        blockers.append("Verified 24-month specific waiting period has not ended.")
                elif months == 36:
                    if claim.is_pre_existing is None:
                        missing.append("Pre-existing-condition status is required to evaluate the verified 36-month waiting period.")
                        continue
                    if claim.is_pre_existing is not True:
                        continue
                    if admission < add_calendar_months(start, 36):
                        blockers.append("Verified 36-month pre-existing disease waiting period has not ended.")
                elif _relevant(item, claim.treatment):
                    missing.append("A relevant verified waiting-period rule has an unsupported duration.")

    if blockers:
        return _report(
            "Policy Blocker Identified (Waiting Period / Exclusion)",
            "A verified policy exclusion or waiting period applies to this claim.", total, verified_rules,
            payable=0.0, patient=round(total, 2), missing=missing, blockers=blockers,
        )

    sufficient, reasons = check_sufficiency(input_issues + missing + precedence_conflicts, verified_rules)
    if not sufficient:
        return _report(
            "Insufficient Evidence — Cannot Determine",
            "Required claim inputs or verified policy evidence are incomplete.", total, verified_rules,
            missing=reasons,
        )

    expenses = dict(claim.itemized_expenses)
    running = total
    steps: list[CalculationStep] = []

    def record(name: str, description: str, after: float) -> None:
        nonlocal running
        before = running
        running = max(0.0, after)
        steps.append(CalculationStep(
            step_name=name,
            description=description,
            amount_before=round(before, 2),
            deduction=round(before - running, 2),
            amount_after=round(running, 2),
        ))

    # The rule's verified source is retained for audit; schedule endorsements are
    # the authoritative active add-ons and override base wording in their scope.
    nonpayable = 0.0 if "consumables_cover" in schedule.endorsements else expenses.get("consumables", 0.0)
    expenses["consumables"] = expenses.get("consumables", 0.0) - nonpayable
    record("non_payables", "Remove non-payable consumables before later deductions.", running - nonpayable)

    if ("room_rent_waiver" in schedule.endorsements or claim.daily_room_rent is None
            or schedule.room_rent_limit_pct is None or claim.daily_room_rent <= 0):
        room_ratio = 1.0
    else:
        entitled = schedule.sum_insured * schedule.room_rent_limit_pct / 100.0
        room_ratio = min(1.0, entitled / claim.daily_room_rent)
    room_rent_deduction = expenses.get("room", 0.0) * (1.0 - room_ratio)
    surgery_deduction = expenses.get("surgery_doctor", 0.0) * (1.0 - room_ratio)
    record("room_rent", "Apply proportionate room-rent deduction to room and surgery/doctor only.", running - room_rent_deduction - surgery_deduction)

    sublimit = _applicable_sublimit(effective_rules, claim.treatment)
    record("sublimit", "Apply the verified applicable disease or procedure sub-limit.", min(running, sublimit) if sublimit is not None else running)
    record("deductible", "Subtract the schedule deductible once per claim.", running - schedule.deductible)
    record("copay", "Apply the schedule co-payment percentage after the deductible.", running * (1.0 - schedule.copay_pct / 100.0))
    record("sum_insured_cap", "Cap the insurer-side estimate at the schedule sum insured.", min(running, schedule.sum_insured))

    payable = round(running, 2)
    patient = round(max(0.0, total - payable), 2)
    has_deduction = payable < round(total, 2)
    outcome = "Pre-Check Estimate (Policy Deductions Apply)" if has_deduction else "Pre-Check Clear (No Policy Blockers Found)"
    return _report(
        outcome,
        "A deterministic educational estimate was calculated from the supplied schedule and verified rules.",
        total, verified_rules, payable=payable, patient=patient, steps=steps,
    )

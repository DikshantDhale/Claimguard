from src.chunker import PolicyChunk
from src.models import (
    DEDUCTION_ORDER,
    SUPPORTED_BILL_CATEGORIES,
    ClaimInput,
    ExtractedRule,
    PolicySchedule,
    VerifiedRule,
)


def validate_inputs(claim: ClaimInput, schedule: PolicySchedule) -> list[str]:
    issues: list[str] = []
    if not claim.treatment.strip():
        issues.append("Treatment is required.")
    if claim.admission_date is None:
        issues.append("Admission date is required.")
    if claim.itemized_expenses.get("room", 0) > 0 and claim.daily_room_rent is None:
        issues.append("Daily room rent is required when room expenses are present.")
    if schedule.sum_insured <= 0:
        issues.append("Sum insured must be greater than zero.")
    if not schedule.policy_start_date:
        issues.append("Policy start date is required.")
    if schedule.continuous_renewal is not True:
        issues.append("Continuous renewal must be confirmed as true.")
    for category, amount in claim.itemized_expenses.items():
        if category not in SUPPORTED_BILL_CATEGORIES:
            issues.append(f"Unsupported bill category: {category}.")
        if amount < 0:
            issues.append(f"Expense amount for {category} cannot be negative.")
    for name, amount in (("daily room rent", claim.daily_room_rent), ("deductible", schedule.deductible), ("co-payment percentage", schedule.copay_pct)):
        if amount is not None and amount < 0:
            issues.append(f"{name.capitalize()} cannot be negative.")
    if schedule.room_rent_limit_pct is not None and schedule.room_rent_limit_pct < 0:
        issues.append("Room-rent limit percentage cannot be negative.")
    return issues


def verify_rules(rules: list[ExtractedRule], retrieved_chunks: list[PolicyChunk]) -> list[VerifiedRule]:
    chunks = {(chunk.source_document, chunk.chunk_id): chunk for chunk in retrieved_chunks}
    verified: list[VerifiedRule] = []
    for rule in rules:
        chunk = chunks.get((rule.source_document, rule.chunk_id))
        reason = None
        if chunk is None:
            reason = "No retrieved chunk matches this source_document and chunk_id."
        elif not rule.quote.strip():
            reason = "The quoted evidence is empty."
        elif rule.quote not in chunk.text:
            reason = "The quoted evidence does not appear verbatim in the identified chunk."
        verified.append(VerifiedRule(
            rule=rule,
            verified=reason is None,
            failure_reason=reason,
            page=chunk.page if reason is None and chunk else None,
            section=chunk.section if reason is None and chunk else None,
        ))
    return verified


def check_sufficiency(input_issues: list[str], verified_rules: list[VerifiedRule]) -> tuple[bool, list[str]]:
    reasons = list(input_issues)
    # An unverified rule can only block a decision when the extractor says it
    # applies to this claim. Non-applicable context is retained in the report,
    # but it is not evidence used to decide the claim.
    reasons.extend(
        f"Rule {item.rule.rule_type} failed quote verification: {item.failure_reason or 'unverified evidence'}."
        for item in verified_rules if not item.verified and item.rule.applies
    )
    orders = [item for item in verified_rules if item.rule.rule_type == "deduction_order"]
    if not orders:
        reasons.append("A verified deduction_order rule is required.")
    elif not any(item.verified and item.rule.value == DEDUCTION_ORDER for item in orders):
        reasons.append("A verified deduction_order rule matching the required order is required.")
    return not reasons, reasons

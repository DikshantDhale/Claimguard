import pytest

from src.models import ClaimInput
from src.pipeline import ClaimGuardPipeline


@pytest.fixture(scope="module")
def pipeline():
    """Use the configured Gemini API for embedding retrieval and rule extraction."""
    return ClaimGuardPipeline()


@pytest.mark.live_llm
def test_cataract_waiting_period_blocks_claim(pipeline):
    claim = ClaimInput(
        schedule_id="SCH-STANDARD-5L",
        treatment="Cataract surgery",
        admission_date="2025-03-01",
        itemized_expenses={"surgery_doctor": 45_000},
    )

    report, audit = pipeline.run(claim)

    assert report.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert report.estimated_insurer_payable == 0.0
    assert any(rule.verified and rule.page is not None for rule in report.verified_rules)
    assert audit["outcome"] == report.outcome


@pytest.mark.live_llm
def test_cataract_estimate_applies_all_verified_deductions(pipeline):
    claim = ClaimInput(
        schedule_id="SCH-STANDARD-5L",
        treatment="Cataract surgery",
        admission_date="2026-06-01",
        daily_room_rent=9_000,
        itemized_expenses={
            "room": 18_000,
            "surgery_doctor": 45_000,
            "diagnostics": 8_000,
            "pharmacy": 6_000,
            "consumables": 3_000,
        },
    )

    report, _ = pipeline.run(claim)

    assert report.outcome == "Pre-Check Estimate (Policy Deductions Apply)"
    assert report.estimated_insurer_payable == 36_000.0
    assert report.verified_rules
    assert all(rule.verified for rule in report.verified_rules)


@pytest.mark.live_llm
def test_cosmetic_rhinoplasty_is_permanently_excluded(pipeline):
    claim = ClaimInput(
        schedule_id="SCH-STANDARD-5L",
        treatment="Cosmetic rhinoplasty",
        admission_date="2026-06-01",
        is_accident=False,
        itemized_expenses={"surgery_doctor": 75_000},
    )

    report, _ = pipeline.run(claim)

    assert report.outcome == "Policy Blocker Identified (Waiting Period / Exclusion)"
    assert report.estimated_insurer_payable == 0.0


@pytest.mark.live_llm
def test_unsupported_ambulance_category_is_insufficient(pipeline):
    claim = ClaimInput(
        schedule_id="SCH-STANDARD-5L",
        treatment="Appendectomy",
        admission_date="2026-06-01",
        itemized_expenses={"surgery_doctor": 45_000, "ambulance": 3_500},
    )

    report, _ = pipeline.run(claim)

    assert report.outcome == "Insufficient Evidence — Cannot Determine"
    assert report.estimated_insurer_payable is None

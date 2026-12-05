from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


SUPPORTED_BILL_CATEGORIES = {"room", "surgery_doctor", "diagnostics", "pharmacy", "consumables"}
DEDUCTION_ORDER = ["non_payables", "room_rent", "sublimit", "deductible", "copay", "sum_insured_cap"]
OUTCOMES = (
    "Policy Blocker Identified (Waiting Period / Exclusion)",
    "Insufficient Evidence — Cannot Determine",
    "Pre-Check Estimate (Policy Deductions Apply)",
    "Pre-Check Clear (No Policy Blockers Found)",
)


def _validate_iso_date(value: str | None) -> str | None:
    if value is not None:
        try:
            date.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("date must be a valid YYYY-MM-DD date") from exc
        if len(value) != 10:
            raise ValueError("date must use YYYY-MM-DD format")
    return value


class PolicySchedule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schedule_id: str
    sum_insured: float
    policy_start_date: str
    continuous_renewal: bool | None
    room_rent_limit_pct: float | None
    deductible: float
    copay_pct: float
    endorsements: list[str] = Field(default_factory=list)

    @field_validator("policy_start_date")
    @classmethod
    def valid_start_date(cls, value: str) -> str:
        return _validate_iso_date(value)  # type: ignore[return-value]


class ClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schedule_id: str
    treatment: str
    # Accepted for the v2 precheck API; excluded from claim/audit payloads.
    policy_id: str | None = Field(default=None, exclude=True)
    admission_date: str | None = None
    discharge_date: str | None = None
    days_admitted: int | None = None
    daily_room_rent: float | None = None
    is_accident: bool = False
    is_pre_existing: bool | None = False
    itemized_expenses: dict[str, float] = Field(default_factory=dict)

    @field_validator("admission_date", "discharge_date")
    @classmethod
    def valid_claim_dates(cls, value: str | None) -> str | None:
        return _validate_iso_date(value)


class ExtractedRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule_type: Literal["waiting_period", "permanent_exclusion", "non_payable", "room_rent_rule", "sublimit", "deductible_copay", "deduction_order"]
    applies: bool
    value: float | int | str | list[str] | None = None
    unit: str | None = None
    affected_categories: list[str] = Field(default_factory=list)
    exempt_categories: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    source_document: str
    chunk_id: str
    quote: str


class VerifiedRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rule: ExtractedRule
    verified: bool
    failure_reason: str | None = None
    page: int | None = None
    section: str | None = None


class CalculationStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_name: str
    description: str
    amount_before: float
    deduction: float
    amount_after: float


class PreCheckReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal[
        "Policy Blocker Identified (Waiting Period / Exclusion)",
        "Insufficient Evidence — Cannot Determine",
        "Pre-Check Estimate (Policy Deductions Apply)",
        "Pre-Check Clear (No Policy Blockers Found)",
    ]
    summary: str
    total_claimed: float
    estimated_insurer_payable: float | None
    estimated_patient_payable: float | None
    calculation_steps: list[CalculationStep] = Field(default_factory=list)
    verified_rules: list[VerifiedRule] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)

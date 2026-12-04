import pytest
from fastapi.testclient import TestClient

from app import app, get_audit_logger, get_pipeline
from src.audit import AuditLogger
from src.models import ClaimInput, PreCheckReport


class FakePipeline:
    schedules = {
        "SCH-STANDARD-5L": object(),
        "SCH-SENIOR-5L-WAIVER": object(),
        "SCH-NEW-3L": object(),
    }

    class Retriever:
        policy_hash = "test-policy-hash"

    retriever = Retriever()

    def run(self, claim: ClaimInput):
        report = PreCheckReport(
            outcome="Pre-Check Estimate (Policy Deductions Apply)",
            summary="Deterministic test estimate.",
            total_claimed=1250.0,
            estimated_insurer_payable=1000.0,
            estimated_patient_payable=250.0,
        )
        trace = {
            "policy_hash": self.retriever.policy_hash,
            "schedule_id": claim.schedule_id,
            "claim": claim.model_dump(mode="json"),
            "verified_rules": [],
            "total_latency_ms": 12.5,
            "llm_meta": {
                "model_used": "fake-model",
                "prompt_tokens": 20,
                "output_tokens": 10,
            },
        }
        return report, trace


@pytest.fixture
def client(tmp_path):
    audit_logger = AuditLogger(str(tmp_path / "audit.sqlite3"))
    app.dependency_overrides[get_pipeline] = FakePipeline
    app.dependency_overrides[get_audit_logger] = lambda: audit_logger
    with TestClient(app) as test_client:
        yield test_client, audit_logger
    app.dependency_overrides.clear()


def sample_claim():
    return {
        "schedule_id": "SCH-STANDARD-5L",
        "treatment": "Appendectomy",
        "admission_date": "2026-06-01",
        "itemized_expenses": {"surgery_doctor": 1250},
    }


def test_health_returns_ok(client):
    response = client[0].get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "policy_hash": "test-policy-hash",
        "schedules_loaded": [
            "SCH-STANDARD-5L",
            "SCH-SENIOR-5L-WAIVER",
            "SCH-NEW-3L",
        ],
    }


def test_schedules_returns_all_presets(client):
    response = client[0].get("/api/schedules")
    assert response.status_code == 200
    assert len(response.json()) == 3


def test_precheck_persists_audit_row(client):
    response = client[0].post("/api/precheck", json=sample_claim())
    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload["audit_id"], int)
    assert payload["report"]["outcome"] == "Pre-Check Estimate (Policy Deductions Apply)"
    assert payload["meta"] == {
        "policy_hash": "test-policy-hash",
        "model_used": "fake-model",
        "total_latency_ms": 12.5,
        "prompt_tokens": 20,
        "output_tokens": 10,
    }
    record = client[1].get_run(payload["audit_id"])
    assert record is not None
    assert record["treatment"] == "Appendectomy"
    assert record["trace"]["verified_rules"] == []


def test_audit_list_and_detail_include_trace_and_missing_is_404(client):
    created = client[0].post("/api/precheck", json=sample_claim()).json()
    audit_id = created["audit_id"]

    recent = client[0].get("/api/audit")
    assert recent.status_code == 200
    assert recent.json()["runs"][0]["id"] == audit_id
    assert "trace_json" not in recent.json()["runs"][0]

    detail = client[0].get(f"/api/audit/{audit_id}")
    assert detail.status_code == 200
    assert detail.json()["trace"]["policy_hash"] == "test-policy-hash"

    missing = client[0].get("/api/audit/99999")
    assert missing.status_code == 404


def test_audit_logger_serializes_non_json_values_safely(tmp_path):
    logger = AuditLogger(str(tmp_path / "safe.sqlite3"))
    claim = ClaimInput(**sample_claim())
    report = PreCheckReport(
        outcome="Insufficient Evidence — Cannot Determine",
        summary="Insufficient test data.",
        total_claimed=0,
        estimated_insurer_payable=None,
        estimated_patient_payable=None,
    )
    audit_id = logger.log_run(claim, report, {"opaque": object()})
    assert logger.get_run(audit_id)["trace"]["opaque"].startswith("<object object at ")

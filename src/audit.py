"""SQLite persistence for ClaimGuard pre-check audit records."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.models import ClaimInput, PreCheckReport


class AuditLogger:
    """Store compact pre-check results and their complete decision trace."""

    def __init__(self, db_path: str = "claimguard_audit.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS precheck_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    policy_hash TEXT,
                    schedule_id TEXT,
                    treatment TEXT,
                    outcome TEXT,
                    total_claimed REAL,
                    estimated_insurer_payable REAL NULL,
                    estimated_patient_payable REAL NULL,
                    model_used TEXT,
                    latency_ms REAL,
                    prompt_tokens INTEGER,
                    output_tokens INTEGER,
                    trace_json TEXT
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def log_run(self, claim: ClaimInput, report: PreCheckReport, audit_trace: dict) -> int:
        llm_meta = audit_trace.get("llm_meta") or {}
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO precheck_runs (
                    created_at, policy_hash, schedule_id, treatment, outcome,
                    total_claimed, estimated_insurer_payable,
                    estimated_patient_payable, model_used, latency_ms,
                    prompt_tokens, output_tokens, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    audit_trace.get("policy_hash"),
                    claim.schedule_id,
                    claim.treatment,
                    report.outcome,
                    report.total_claimed,
                    report.estimated_insurer_payable,
                    report.estimated_patient_payable,
                    llm_meta.get("model_used"),
                    audit_trace.get("total_latency_ms", llm_meta.get("latency_ms")),
                    llm_meta.get("prompt_tokens"),
                    llm_meta.get("output_tokens"),
                    json.dumps(
                        {**audit_trace, "report": report.model_dump(mode="json")},
                        default=str,
                        ensure_ascii=False,
                    ),
                ),
            )
            return int(cursor.lastrowid)

    def list_recent(self, limit: int = 10) -> list[dict[str, Any]]:
        safe_limit = max(0, int(limit))
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                """
                SELECT id, created_at, policy_hash, schedule_id, treatment, outcome,
                       total_claimed, estimated_insurer_payable,
                       estimated_patient_payable, model_used, latency_ms,
                       prompt_tokens, output_tokens
                FROM precheck_runs ORDER BY id DESC LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                "SELECT * FROM precheck_runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        trace_json = result.pop("trace_json")
        try:
            result["trace"] = json.loads(trace_json) if trace_json else {}
        except (TypeError, json.JSONDecodeError):
            result["trace"] = {}
        return result

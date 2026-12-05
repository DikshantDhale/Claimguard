"""Persistent SQLite storage for user chat sessions and turns."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid


class ChatStore:
    def __init__(self, db_path: str | Path = "chat_sessions.sqlite"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._memory = sqlite3.connect(":memory:", check_same_thread=False) if self.db_path == ":memory:" else None
        with self._connect() as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    policy_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_messages_session_id ON chat_messages(session_id, id);
            """)

    def _connect(self):
        if self._memory is not None:
            return self._memory
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @staticmethod
    def _session(row) -> dict[str, Any]:
        return dict(row)

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute("SELECT * FROM chat_sessions ORDER BY updated_at DESC, id DESC").fetchall()
        return [self._session(row) for row in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                return None
            session = self._session(row)
            messages = connection.execute(
                "SELECT id, role, content, citations_json, created_at FROM chat_messages WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        import json
        session["messages"] = [{**dict(message), "citations": json.loads(message["citations_json"])} for message in messages]
        for message in session["messages"]:
            message.pop("citations_json", None)
        return session

    def save_turn(self, session_id: str | None, policy_id: str, user_message: str,
                  assistant_message: str, citations: list[dict[str, Any]]) -> dict[str, Any]:
        import json
        now = datetime.now(timezone.utc).isoformat()
        session_id = session_id or str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute("SELECT 1 FROM chat_sessions WHERE id = ?", (session_id,)).fetchone()
            if not exists:
                title = user_message.strip().replace("\n", " ")[:72] or "Policy question"
                connection.execute("INSERT INTO chat_sessions(id, policy_id, title, created_at, updated_at) VALUES(?,?,?,?,?)",
                                   (session_id, policy_id, title, now, now))
            else:
                connection.execute("UPDATE chat_sessions SET policy_id = ?, updated_at = ? WHERE id = ?",
                                   (policy_id, now, session_id))
            connection.executemany(
                "INSERT INTO chat_messages(session_id, role, content, citations_json, created_at) VALUES(?,?,?,?,?)",
                [(session_id, "user", user_message, "[]", now),
                 (session_id, "assistant", assistant_message, json.dumps(citations, ensure_ascii=False), now)],
            )
        return self.get_session(session_id)  # type: ignore[return-value]

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
            return cursor.rowcount > 0

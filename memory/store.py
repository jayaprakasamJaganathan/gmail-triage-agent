"""Persistent SQLite memory for user feedback, sender overrides, and audit logs."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from schemas.models import RecommendedAction


class MemoryStore:
    """Stores durable sender preferences and an immutable audit trail of runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sender_preferences (
                    sender_email TEXT PRIMARY KEY,
                    preferred_action TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    sender_email TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    action TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    detail TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    def set_sender_preference(
        self,
        sender_email: str,
        preferred_action: RecommendedAction,
        note: str = "",
    ) -> None:
        """Persist a user override for future emails from the given sender."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sender_preferences (sender_email, preferred_action, note, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(sender_email) DO UPDATE SET
                    preferred_action = excluded.preferred_action,
                    note = excluded.note,
                    updated_at = excluded.updated_at
                """,
                (sender_email.lower(), preferred_action.value, note, now),
            )

    def get_sender_preference(self, sender_email: str) -> RecommendedAction | None:
        """Look up a previously stored user override for a sender email."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT preferred_action FROM sender_preferences WHERE sender_email = ?",
                (sender_email.lower(),),
            ).fetchone()
        if not row:
            return None
        return RecommendedAction(row["preferred_action"])

    def log_action(
        self,
        run_id: str,
        message_id: str,
        sender_email: str,
        subject: str,
        action: str,
        dry_run: bool,
        status: str,
        detail: str = "",
    ) -> None:
        """Record an executed or simulated email mutation in the audit log."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audit_log
                    (run_id, message_id, sender_email, subject, action, dry_run, status, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    message_id,
                    sender_email,
                    subject,
                    action,
                    int(dry_run),
                    status,
                    detail,
                    now,
                ),
            )

    def recent_audit_logs(self, limit: int = 20) -> list[dict[str, object]]:
        """Return the most recent audit log entries."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

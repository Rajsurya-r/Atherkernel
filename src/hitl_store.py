"""SQLite-backed Human-in-the-Loop (HITL) review queue with parameterized queries."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Optional


class HITLStore:
    """Thread-safe persistent queue for completions escalated to human review."""

    def __init__(self, db_path: str = "./aether_hitl.sqlite3") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    prefix_sha256 TEXT NOT NULL,
                    backend_used TEXT NOT NULL,
                    confidence_score REAL NOT NULL,
                    diagnostic TEXT NOT NULL,
                    findings_json TEXT NOT NULL,
                    infill_code TEXT NOT NULL,
                    decided_by TEXT,
                    decided_at TEXT,
                    decision_note TEXT
                );
                """
            )
            self._conn.commit()

    def create_ticket(
        self,
        *,
        prefix_sha256: str,
        backend_used: str,
        confidence_score: float,
        diagnostic: str,
        findings: list[dict[str, Any]],
        infill_code: str,
    ) -> str:
        ticket_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hitl_tickets (
                    ticket_id, created_at, status, prefix_sha256, backend_used,
                    confidence_score, diagnostic, findings_json, infill_code
                ) VALUES (?, ?, 'pending', ?, ?, ?, ?, ?, ?);
                """,
                (
                    ticket_id,
                    now,
                    prefix_sha256,
                    backend_used,
                    float(confidence_score),
                    diagnostic,
                    json.dumps(findings),
                    infill_code,
                ),
            )
            self._conn.commit()
        return ticket_id

    def list_pending(self, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM hitl_tickets WHERE status = 'pending' ORDER BY created_at DESC LIMIT ?;",
                (safe_limit,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_ticket(self, ticket_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM hitl_tickets WHERE ticket_id = ?;",
                (ticket_id,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def decide(
        self,
        ticket_id: str,
        *,
        decision: str,
        decided_by: str,
        note: str = "",
    ) -> Optional[dict[str, Any]]:
        if decision not in ("approved", "rejected"):
            raise ValueError("decision must be 'approved' or 'rejected'")
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE hitl_tickets
                SET status = ?, decided_by = ?, decided_at = ?, decision_note = ?
                WHERE ticket_id = ? AND status = 'pending';
                """,
                (decision, decided_by, now, note[:500], ticket_id),
            )
            self._conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_ticket(ticket_id)

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "ticket_id": row["ticket_id"],
            "created_at": row["created_at"],
            "status": row["status"],
            "prefix_sha256": row["prefix_sha256"],
            "backend_used": row["backend_used"],
            "confidence_score": row["confidence_score"],
            "diagnostic": row["diagnostic"],
            "findings": json.loads(row["findings_json"]),
            "infill_code": row["infill_code"],
            "decided_by": row["decided_by"],
            "decided_at": row["decided_at"],
            "decision_note": row["decision_note"],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

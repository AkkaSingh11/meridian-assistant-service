"""SQLite repository for dispute jobs. The database is the source of truth.

Status changes are conditional UPDATEs, so each transition is atomic and a job
cannot be claimed or re-queued twice.
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone

from app.schemas import DisputeEnrichment, DisputeJob, DisputeRequest, JobStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS disputes (
    id               TEXT PRIMARY KEY,
    customer_id      TEXT NOT NULL,
    transaction_id   TEXT NOT NULL UNIQUE,
    amount           TEXT NOT NULL,
    dispute_reason   TEXT NOT NULL,
    status           TEXT NOT NULL,
    attempts         INTEGER NOT NULL DEFAULT 0,
    last_error       TEXT,
    risk_level       TEXT,
    dispute_category TEXT,
    summary          TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    started_at       TEXT,
    finished_at      TEXT
);
CREATE INDEX IF NOT EXISTS idx_disputes_status ON disputes (status, created_at);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_job(row: sqlite3.Row) -> DisputeJob:
    enrichment = None
    if row["risk_level"] is not None:
        enrichment = DisputeEnrichment(
            risk_level=row["risk_level"],
            dispute_category=row["dispute_category"],
            summary=row["summary"],
        )
    return DisputeJob(
        job_id=row["id"],
        status=row["status"],
        customer_id=row["customer_id"],
        transaction_id=row["transaction_id"],
        amount=row["amount"],
        dispute_reason=row["dispute_reason"],
        attempts=row["attempts"],
        last_error=row["last_error"],
        enrichment=enrichment,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )


class DisputeRepository:
    def __init__(self, db_path: str) -> None:
        # Autocommit: every statement is its own transaction. All access is
        # from the event loop thread, so calls are naturally serialised.
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- ingestion -----------------------------------------------------------

    def create_or_get(self, request: DisputeRequest) -> tuple[DisputeJob, bool]:
        """Insert a job, or return the existing one for this transaction_id.

        The UNIQUE constraint decides, so concurrent duplicates cannot both win.
        """
        job_id = str(uuid.uuid4())
        now = _now()
        try:
            self._conn.execute(
                "INSERT INTO disputes (id, customer_id, transaction_id, amount,"
                " dispute_reason, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, request.customer_id, request.transaction_id, str(request.amount),
                 request.dispute_reason, JobStatus.QUEUED, now, now),
            )
        except sqlite3.IntegrityError:
            row = self._conn.execute(
                "SELECT * FROM disputes WHERE transaction_id = ?", (request.transaction_id,)
            ).fetchone()
            return _to_job(row), False
        return self.get(job_id), True  # type: ignore[return-value]

    # --- reads ---------------------------------------------------------------

    def get(self, job_id: str) -> DisputeJob | None:
        row = self._conn.execute("SELECT * FROM disputes WHERE id = ?", (job_id,)).fetchone()
        return _to_job(row) if row else None

    def list(
        self, status: JobStatus | None = None, limit: int = 50, offset: int = 0
    ) -> list[DisputeJob]:
        if status is None:
            rows = self._conn.execute(
                "SELECT * FROM disputes ORDER BY created_at, id LIMIT ? OFFSET ?",
                (limit, offset),
            )
        else:
            rows = self._conn.execute(
                "SELECT * FROM disputes WHERE status = ?"
                " ORDER BY created_at, id LIMIT ? OFFSET ?",
                (status, limit, offset),
            )
        return [_to_job(row) for row in rows]

    def counts_by_status(self) -> dict[JobStatus, int]:
        counts = {status: 0 for status in JobStatus}
        for row in self._conn.execute(
            "SELECT status, COUNT(*) AS n FROM disputes GROUP BY status"
        ):
            counts[JobStatus(row["status"])] = row["n"]
        return counts

    def average_processing_seconds(self) -> float | None:
        row = self._conn.execute(
            "SELECT AVG((julianday(finished_at) - julianday(started_at)) * 86400.0) AS avg"
            " FROM disputes WHERE status = ?",
            (JobStatus.DONE,),
        ).fetchone()
        return round(row["avg"], 4) if row["avg"] is not None else None

    # --- worker transitions --------------------------------------------------

    def claim(self, job_id: str) -> bool:
        """QUEUED -> RUNNING. False if the job is not QUEUED (already taken)."""
        now = _now()
        cursor = self._conn.execute(
            "UPDATE disputes SET status = ?, started_at = ?, finished_at = NULL,"
            " updated_at = ? WHERE id = ? AND status = ?",
            (JobStatus.RUNNING, now, now, job_id, JobStatus.QUEUED),
        )
        return cursor.rowcount == 1

    def record_attempt(self, job_id: str, attempt: int) -> None:
        self._conn.execute(
            "UPDATE disputes SET attempts = ?, updated_at = ? WHERE id = ?",
            (attempt, _now(), job_id),
        )

    def record_error(self, job_id: str, error: str) -> None:
        self._conn.execute(
            "UPDATE disputes SET last_error = ?, updated_at = ? WHERE id = ?",
            (error[:500], _now(), job_id),
        )

    def mark_done(self, job_id: str, enrichment: DisputeEnrichment) -> None:
        now = _now()
        self._conn.execute(
            "UPDATE disputes SET status = ?, risk_level = ?, dispute_category = ?,"
            " summary = ?, last_error = NULL, finished_at = ?, updated_at = ?"
            " WHERE id = ? AND status = ?",
            (JobStatus.DONE, enrichment.risk_level, enrichment.dispute_category,
             enrichment.summary, now, now, job_id, JobStatus.RUNNING),
        )

    def mark_failed(self, job_id: str, error: str) -> None:
        now = _now()
        self._conn.execute(
            "UPDATE disputes SET status = ?, last_error = ?, finished_at = ?,"
            " updated_at = ? WHERE id = ? AND status = ?",
            (JobStatus.FAILED, error[:500], now, now, job_id, JobStatus.RUNNING),
        )

    # --- manual retry and recovery -------------------------------------------

    def requeue_failed(self, job_id: str) -> bool:
        """FAILED -> QUEUED with a fresh attempt budget. False if not FAILED."""
        cursor = self._conn.execute(
            "UPDATE disputes SET status = ?, attempts = 0, last_error = NULL,"
            " started_at = NULL, finished_at = NULL, updated_at = ?"
            " WHERE id = ? AND status = ?",
            (JobStatus.QUEUED, _now(), job_id, JobStatus.FAILED),
        )
        return cursor.rowcount == 1

    def recover_unfinished(self) -> list[str]:
        """After a restart: put interrupted jobs back to QUEUED and list all QUEUED ids."""
        self._conn.execute(
            "UPDATE disputes SET status = ?, started_at = NULL, updated_at = ?"
            " WHERE status = ?",
            (JobStatus.QUEUED, _now(), JobStatus.RUNNING),
        )
        rows = self._conn.execute(
            "SELECT id FROM disputes WHERE status = ? ORDER BY created_at, id",
            (JobStatus.QUEUED,),
        )
        return [row["id"] for row in rows]

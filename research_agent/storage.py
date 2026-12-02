"""SQLite persistence for the evidence ledger and generated reports.

All database access goes through ResearchStore, so moving to Postgres or a
hosted database later means replacing this one class.

Reports, run metrics and follow-up threads are scoped to a workspace
(ResearchStore(db, workspace=...) or store.for_workspace(name)); the default
store is the "default" workspace. The evidence ledger (save_evidence /
load_evidence) is one global table, deduplicated on (claim, url).
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Iterator, List, Optional

from .types import EVIDENCE_COLUMNS, EvidenceRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    claim TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    publication_date TEXT,
    source_type TEXT NOT NULL,
    evidence TEXT NOT NULL,
    confidence TEXT,
    related_company TEXT,
    report_section TEXT,
    UNIQUE(claim, url)
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    evidence_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT,
    verification_json TEXT,
    evidence_json TEXT,
    workspace TEXT NOT NULL DEFAULT 'default'
);

CREATE TABLE IF NOT EXISTS run_metrics (
    report_id INTEGER PRIMARY KEY,
    metrics_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS followup_threads (
    report_id INTEGER PRIMARY KEY,
    followups_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

DEFAULT_WORKSPACE = "default"

# Columns added after the first schema; older database files get them via
# ALTER TABLE so existing reports keep loading. Rows that predate workspaces
# land in the "default" workspace.
REPORT_MIGRATIONS = {
    "status": "TEXT",
    "verification_json": "TEXT",
    "evidence_json": "TEXT",
    "workspace": f"TEXT NOT NULL DEFAULT '{DEFAULT_WORKSPACE}'",
}
# Reports saved before status tracking existed were never verified.
LEGACY_REPORT_STATUS = "unverified"
PENDING_STATUS = "pending"
INTERRUPTED_STATUS = "interrupted"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(moment: datetime) -> str:
    # One fixed format (…+00:00), so timestamps compare correctly as strings.
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


class ResearchStore:
    def __init__(self, db_path: str, workspace: str = DEFAULT_WORKSPACE, _migrate: bool = True):
        self.db_path = db_path
        self.workspace = (workspace or "").strip() or DEFAULT_WORKSPACE
        if not _migrate:
            return
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            existing = {row["name"] for row in conn.execute("PRAGMA table_info(reports)")}
            for column, column_type in REPORT_MIGRATIONS.items():
                if column not in existing:
                    try:
                        conn.execute(f"ALTER TABLE reports ADD COLUMN {column} {column_type}")
                    except sqlite3.OperationalError as error:
                        # Another process may have migrated the file meanwhile.
                        if "duplicate column" not in str(error).lower():
                            raise

    def for_workspace(self, name: str) -> "ResearchStore":
        """A store on the same database whose reports are limited to workspace `name`."""
        return ResearchStore(self.db_path, workspace=name, _migrate=False)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection that commits on success and always closes."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _owns(self, conn: sqlite3.Connection, report_id: int) -> bool:
        row = conn.execute(
            "SELECT 1 FROM reports WHERE id = ? AND workspace = ?", (report_id, self.workspace)
        ).fetchone()
        return row is not None

    def _require_owned(self, conn: sqlite3.Connection, report_id: int) -> None:
        if not self._owns(conn, report_id):
            raise KeyError(f"Report {report_id} not found in workspace {self.workspace!r}.")

    # ---------------- Evidence ledger ----------------
    def save_evidence(self, records: List[EvidenceRecord]) -> None:
        """Insert records, skipping any (claim, url) pair already stored."""
        rows = [tuple(record.get(col) for col in EVIDENCE_COLUMNS) for record in records]
        with self._connect() as conn:
            conn.executemany(
                f"INSERT OR IGNORE INTO evidence ({', '.join(EVIDENCE_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in EVIDENCE_COLUMNS)})",
                rows,
            )

    def load_evidence(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM evidence ORDER BY id").fetchall()
        return [dict(row) for row in rows]

    # ---------------- Reports ----------------
    def save_report(
        self,
        question: str,
        report_markdown: str,
        evidence_count: int,
        status: str = PENDING_STATUS,
        evidence_records: Optional[List[dict]] = None,
    ) -> int:
        """Save one generated report in this workspace and return its database id.

        The ordered evidence snapshot is stored with it so the report's
        positional E-labels (E1 = first record) still resolve later.
        """
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO reports (question, report_markdown, evidence_count, created_at, "
                "status, evidence_json, workspace) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    question,
                    report_markdown,
                    evidence_count,
                    _timestamp(_now()),
                    status,
                    _to_json(evidence_records),
                    self.workspace,
                ),
            )
            return cursor.lastrowid

    def finalize_report(
        self,
        report_id: int,
        report_markdown: str,
        status: str,
        verification: dict,
        evidence_records: List[dict],
    ) -> None:
        """Record the verification outcome (PASS/FAIL) for a pending report."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE reports SET report_markdown = ?, status = ?, verification_json = ?, "
                "evidence_json = ?, evidence_count = ? WHERE id = ? AND workspace = ?",
                (
                    report_markdown,
                    status,
                    _to_json(verification),
                    _to_json(evidence_records),
                    len(evidence_records),
                    report_id,
                    self.workspace,
                ),
            )

    def update_report(self, report_id: int, report_markdown: str) -> None:
        """Replace a saved report's markdown and send it back through verification.

        One UPDATE sets the new text, status 'pending' and clears the stored
        verification, so an approved (PASS) report can never be silently
        replaced by unverified text.
        """
        with self._connect() as conn:
            conn.execute(
                "UPDATE reports SET report_markdown = ?, status = ?, verification_json = NULL "
                "WHERE id = ? AND workspace = ?",
                (report_markdown, PENDING_STATUS, report_id, self.workspace),
            )

    def list_reports(self, limit: int = 20, query: Optional[str] = None) -> List[dict]:
        """Lightweight history rows (no markdown or JSON blobs), most recent first.

        `query` keeps only reports whose question contains it (case-insensitive,
        literal substring; % and _ are not wildcards).
        """
        sql = (
            "SELECT id, question, evidence_count, created_at, status FROM reports "
            "WHERE workspace = ?"
        )
        params: list = [self.workspace]
        query = (query or "").strip()
        if query:
            sql += " AND instr(lower(question), lower(?)) > 0"
            params.append(query)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        reports = [dict(row) for row in rows]
        for report in reports:
            report["status"] = report.get("status") or LEGACY_REPORT_STATUS
        return reports

    def get_report(self, report_id: int) -> Optional[dict]:
        """One saved report with its verification and ordered evidence decoded.

        Returns None for an unknown id or a report in another workspace.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE id = ? AND workspace = ?", (report_id, self.workspace)
            ).fetchone()
        if row is None:
            return None
        report = dict(row)
        report["status"] = report.get("status") or LEGACY_REPORT_STATUS
        report["verification"] = json.loads(report.get("verification_json") or "null") or {}
        report["evidence_records"] = json.loads(report.get("evidence_json") or "null") or []
        return report

    def count_evidence(self) -> int:
        """Records in the (global) evidence ledger."""
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]

    def count_reports(self) -> int:
        """Reports saved in this workspace."""
        with self._connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM reports WHERE workspace = ?", (self.workspace,)
            ).fetchone()[0]

    def load_reports(self) -> List[dict]:
        """This workspace's reports, most recent first. Pre-migration rows report "unverified"."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports WHERE workspace = ? ORDER BY id DESC", (self.workspace,)
            ).fetchall()
        reports = [dict(row) for row in rows]
        for report in reports:
            report["status"] = report.get("status") or LEGACY_REPORT_STATUS
        return reports

    def mark_stale_pending(self, older_than_minutes: int = 30) -> int:
        """Mark this workspace's 'pending' reports older than the cutoff as 'interrupted'.

        A run that crashed or was closed mid-pipeline never reaches finalize_report;
        call this at startup so such reports stop looking like they are in progress.
        Returns the number of rows changed.
        """
        cutoff = _timestamp(_now() - timedelta(minutes=older_than_minutes))
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE reports SET status = ? WHERE status = ? AND workspace = ? AND created_at < ?",
                (INTERRUPTED_STATUS, PENDING_STATUS, self.workspace, cutoff),
            )
            return cursor.rowcount

    # ---------------- Run metrics ----------------
    def save_run_metrics(self, report_id: int, metrics: dict) -> None:
        """Store (replace) usage/latency metrics for one report's run.

        Raises KeyError if the report is not in this workspace.
        """
        with self._connect() as conn:
            self._require_owned(conn, report_id)
            conn.execute(
                "INSERT OR REPLACE INTO run_metrics (report_id, metrics_json, updated_at) "
                "VALUES (?, ?, ?)",
                (report_id, _to_json(metrics or {}), _timestamp(_now())),
            )

    def get_run_metrics(self, report_id: int) -> Optional[dict]:
        """The stored metrics, or None if none were saved (or the report is in another workspace)."""
        with self._connect() as conn:
            if not self._owns(conn, report_id):
                return None
            row = conn.execute(
                "SELECT metrics_json FROM run_metrics WHERE report_id = ?", (report_id,)
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["metrics_json"])

    # ---------------- Follow-up threads ----------------
    def save_followup_thread(
        self, report_id: int, followups: List[dict], evidence_records: List[dict]
    ) -> None:
        """Replace the stored follow-up thread (Q/A list + combined evidence) for a report.

        Raises KeyError if the report is not in this workspace.
        """
        with self._connect() as conn:
            self._require_owned(conn, report_id)
            conn.execute(
                "INSERT OR REPLACE INTO followup_threads "
                "(report_id, followups_json, evidence_json, updated_at) VALUES (?, ?, ?, ?)",
                (
                    report_id,
                    _to_json(list(followups or [])),
                    _to_json(list(evidence_records or [])),
                    _timestamp(_now()),
                ),
            )

    def load_followup_thread(self, report_id: int) -> dict:
        """{"followups": [...], "evidence_records": [...]}; empty lists when nothing is stored."""
        empty = {"followups": [], "evidence_records": []}
        with self._connect() as conn:
            if not self._owns(conn, report_id):
                return empty
            row = conn.execute(
                "SELECT followups_json, evidence_json FROM followup_threads WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        if row is None:
            return empty
        return {
            "followups": json.loads(row["followups_json"] or "[]") or [],
            "evidence_records": json.loads(row["evidence_json"] or "[]") or [],
        }


def _to_json(value: object) -> Optional[str]:
    return None if value is None else json.dumps(value, default=str)

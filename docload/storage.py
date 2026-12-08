"""SQLite storage for processed documents and their findings."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from typing import Any, Iterator

from .config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id            TEXT PRIMARY KEY,      -- content hash of the PDF
    filename          TEXT NOT NULL,
    stored_path       TEXT NOT NULL,
    source            TEXT NOT NULL,         -- cli | api | email
    sender            TEXT,
    subject           TEXT,
    status            TEXT NOT NULL,         -- processing | done | failed
    error             TEXT,
    department        TEXT,
    confidence        REAL,
    dept_scores       TEXT,                  -- JSON
    language          TEXT,
    page_count        INTEGER,
    summary_json      TEXT,
    summary_md        TEXT,
    highlighted_path  TEXT,
    indexed           INTEGER DEFAULT 0,
    routed_to         TEXT,                  -- JSON list of addresses
    warnings          TEXT,                  -- JSON list
    created_at        TEXT NOT NULL,
    processed_at      TEXT
);
CREATE TABLE IF NOT EXISTS findings (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id    TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    kind      TEXT NOT NULL,
    value     TEXT NOT NULL,
    context   TEXT,
    page      INTEGER,
    lang      TEXT,
    date_iso  TEXT
);
CREATE INDEX IF NOT EXISTS idx_findings_doc ON findings(doc_id);
CREATE INDEX IF NOT EXISTS idx_findings_date ON findings(date_iso);
CREATE INDEX IF NOT EXISTS idx_documents_dept ON documents(department);
"""

JSON_FIELDS = ("dept_scores", "summary_json", "routed_to", "warnings")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    settings = get_settings()
    settings.ensure_dirs()
    conn = sqlite3.connect(settings.db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    data = dict(row)
    for key in JSON_FIELDS:
        if data.get(key):
            data[key] = json.loads(data[key])
    if "indexed" in data:
        data["indexed"] = bool(data["indexed"])
    return data


def start_document(doc_id: str, filename: str, stored_path: str, source: str,
                   sender: str | None = None, subject: str | None = None) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO documents (doc_id, filename, stored_path, source, sender, subject, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)
               ON CONFLICT(doc_id) DO UPDATE SET status='processing', error=NULL, filename=excluded.filename,
                   stored_path=excluded.stored_path""",
            (doc_id, filename, stored_path, source, sender, subject, _now()),
        )


def save_result(doc_id: str, result: dict[str, Any]) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE documents SET status='done', error=NULL, department=?, confidence=?, dept_scores=?, language=?,
                   page_count=?, summary_json=?, summary_md=?, highlighted_path=?, indexed=?, warnings=?,
                   processed_at=? WHERE doc_id=?""",
            (
                result.get("department"),
                result.get("confidence"),
                json.dumps(result.get("department_scores") or {}),
                result.get("language"),
                result.get("page_count"),
                json.dumps(result["summary"]) if result.get("summary") else None,
                result.get("summary_markdown"),
                result.get("highlighted_pdf"),
                int(bool(result.get("indexed"))),
                json.dumps(result.get("warnings") or []),
                _now(),
                doc_id,
            ),
        )
        conn.execute("DELETE FROM findings WHERE doc_id=?", (doc_id,))
        conn.executemany(
            "INSERT INTO findings (doc_id, kind, value, context, page, lang, date_iso) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (doc_id, f["kind"], f["value"], f.get("context"), f.get("page"), f.get("lang"), f.get("date_iso"))
                for f in result.get("findings", [])
            ],
        )


def mark_failed(doc_id: str, error: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE documents SET status='failed', error=?, processed_at=? WHERE doc_id=?",
                     (error[:2000], _now(), doc_id))


def set_routed(doc_id: str, addresses: list[str]) -> None:
    with connect() as conn:
        conn.execute("UPDATE documents SET routed_to=? WHERE doc_id=?", (json.dumps(addresses), doc_id))


def get_document(doc_id: str) -> dict[str, Any] | None:
    with connect() as conn:
        doc = _row(conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone())
        if doc:
            doc["findings"] = [dict(r) for r in conn.execute(
                "SELECT kind, value, context, page, lang, date_iso FROM findings WHERE doc_id=? ORDER BY page, id",
                (doc_id,),
            )]
        return doc


def list_documents(department: str | None = None, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    query = ("SELECT doc_id, filename, source, sender, status, department, confidence, language, page_count, "
             "created_at, processed_at FROM documents WHERE 1=1")
    params: list[Any] = []
    if department:
        query += " AND lower(department)=lower(?)"
        params.append(department)
    if status:
        query += " AND status=?"
        params.append(status)
    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with connect() as conn:
        return [_row(r) for r in conn.execute(query, params)]


def upcoming_deadlines(days: int = 30, department: str | None = None) -> list[dict[str, Any]]:
    today = date.today()
    query = """SELECT f.value, f.date_iso, f.context, f.page, d.doc_id, d.filename, d.department
               FROM findings f JOIN documents d ON d.doc_id = f.doc_id
               WHERE f.kind='deadline' AND f.date_iso BETWEEN ? AND ?"""
    params: list[Any] = [today.isoformat(), (today + timedelta(days=days)).isoformat()]
    if department:
        query += " AND lower(d.department)=lower(?)"
        params.append(department)
    query += " ORDER BY f.date_iso"
    with connect() as conn:
        return [dict(r) for r in conn.execute(query, params)]

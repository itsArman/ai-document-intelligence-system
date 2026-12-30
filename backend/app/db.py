"""SQLite storage with indexes, processing history and correction audit.

Schema is PostgreSQL-ready: plain types, JSON stored as TEXT, no SQLite-only
functions in queries. ``init_db`` is idempotent and applies the small
in-place migration (invoice_number column) for databases created by earlier
versions — see README "Database" section.
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime

DB_PATH = os.getenv("DATABASE_PATH", os.path.join(os.path.dirname(__file__), "..", "data.db"))
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_type TEXT, size_bytes INTEGER,
  status TEXT NOT NULL DEFAULT 'queued',          -- queued|processing|completed|failed
  invoice_number TEXT,
  extracted_text TEXT, result_json TEXT, validation_errors TEXT,
  manual_review INTEGER NOT NULL DEFAULT 0, error TEXT, processing_meta TEXT,
  ai_decision_json TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS processing_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, document_id TEXT NOT NULL,
  event TEXT NOT NULL, detail TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at);
CREATE INDEX IF NOT EXISTS idx_documents_manual_review ON documents(manual_review);
CREATE INDEX IF NOT EXISTS idx_history_document ON processing_history(document_id);
CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT, event TEXT NOT NULL, ip TEXT,
  detail TEXT, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA busy_timeout=30000")
    return c


def init_db() -> None:
    """Create tables/indexes if needed; migrate older databases in place."""
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    with _lock, conn() as c:
        c.executescript(SCHEMA)
        cols = {r[1] for r in c.execute("PRAGMA table_info(documents)")}
        if "invoice_number" not in cols:  # migration from the first MVP schema
            c.execute("ALTER TABLE documents ADD COLUMN invoice_number TEXT")
            for row in c.execute(
                "SELECT id, result_json FROM documents WHERE result_json IS NOT NULL"
            ):
                try:
                    number = json.loads(row[1]).get("invoice_number")
                except Exception:
                    number = None
                if number:
                    c.execute("UPDATE documents SET invoice_number=? WHERE id=?", (number, row[0]))
        if "ai_decision_json" not in cols:  # migration: Articul8 advisory layer
            c.execute("ALTER TABLE documents ADD COLUMN ai_decision_json TEXT")
        if "content_hash" not in cols:  # migration: duplicate-content guard
            c.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        c.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_documents_invoice ON documents(invoice_number)")


def _history(c, doc_id: str, event: str, detail: str | None = None) -> None:
    c.execute(
        "INSERT INTO processing_history(document_id,event,detail,created_at) VALUES(?,?,?,?)",
        (doc_id, event, detail, _now()),
    )


def create_document(filename: str, size: int) -> str:
    doc_id, now = str(uuid.uuid4()), _now()
    with _lock, conn() as c:
        c.execute(
            "INSERT INTO documents(id,filename,file_type,size_bytes,created_at,"
            "updated_at) VALUES(?,?,?,?,?,?)",
            (doc_id, filename, os.path.splitext(filename)[1].lower(), size, now, now),
        )
        _history(c, doc_id, "queued")
    return doc_id


def update_document(doc_id: str, **kw) -> None:
    """Update fields, keep invoice_number column in sync, record history."""
    if "result_json" in kw and kw["result_json"]:
        try:
            kw["invoice_number"] = json.loads(kw["result_json"]).get("invoice_number")
        except Exception:
            pass
    allowed = {
        "filename",
        "file_type",
        "size_bytes",
        "status",
        "invoice_number",
        "extracted_text",
        "result_json",
        "validation_errors",
        "manual_review",
        "error",
        "processing_meta",
        "ai_decision_json",
        "content_hash",
    }
    kw = {k: v for k, v in kw.items() if k in allowed}
    kw["updated_at"] = _now()
    cols = ", ".join(f"{k}=?" for k in kw)
    with _lock, conn() as c:
        cur = c.execute(f"UPDATE documents SET {cols} WHERE id=?", (*kw.values(), doc_id))
        # A worker finishing after the document was deleted (clear-all)
        # must not recreate it or leave orphan history behind.
        if cur.rowcount:
            _history(c, doc_id, kw.get("status", "updated"), kw.get("error"))


def record_event(doc_id: str, event: str, detail: str | None = None) -> None:
    """Append an audit/history event (e.g. manual correction) for a document."""
    with _lock, conn() as c:
        if c.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
            _history(c, doc_id, event, detail)


def get_document(doc_id: str) -> dict | None:
    with conn() as c:
        r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    return _row(r) if r else None


def documents_by_ids(ids: list[str]) -> list[dict]:
    """Documents for the given ids, in the requested order; unknown ids skipped."""
    if not ids:
        return []
    found = {}
    with conn() as c:
        for i in range(0, len(ids), 500):  # stay under SQLite variable limits
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            for r in c.execute(f"SELECT * FROM documents WHERE id IN ({marks})", chunk):
                found[r["id"]] = _row(r)
    return [found[i] for i in ids if i in found]


def list_documents(
    limit: int = 200,
    offset: int = 0,
    status: str | None = None,
    manual_review: bool | None = None,
    summary: bool = False,
) -> list[dict]:
    """Newest first, with optional status/manual-review filters + pagination.

    summary=True (dashboard list/polling) omits the heavy columns
    (extracted_text, ai_decision) so a 50-row poll stays a few KB;
    detail/export/search fetch full rows.
    """
    where, params = [], []
    if status:
        where.append("status=?")
        params.append(status)
    if manual_review is not None:
        where.append("manual_review=?")
        params.append(int(manual_review))
    cols = (
        "*"
        if not summary
        else (
            "id, filename, status, size_bytes, content_hash, result_json, "
            "validation_errors, manual_review, error, processing_meta, created_at, updated_at"
        )
    )
    sql = f"SELECT {cols} FROM documents"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    with conn() as c:
        return [_row(r) for r in c.execute(sql, (*params, limit, offset))]


def count_documents(status: str | None = None, manual_review: bool | None = None) -> int:
    where, params = [], []
    if status:
        where.append("status=?")
        params.append(status)
    if manual_review is not None:
        where.append("manual_review=?")
        params.append(int(manual_review))
    sql = "SELECT COUNT(*) FROM documents"
    if where:
        sql += " WHERE " + " AND ".join(where)
    with conn() as c:
        return c.execute(sql, params).fetchone()[0]


def stats() -> dict:
    """Aggregate counts for the dashboard / stats endpoint.

    Includes advisory-AI (Articul8) agreement statistics when decisions
    exist; ``ai_agreement_rate`` is None until at least one routing
    decision has an agreement value (never a fabricated 0/100%).
    """
    with conn() as c:
        by_status = {
            r[0]: r[1] for r in c.execute("SELECT status, COUNT(*) FROM documents GROUP BY status")
        }
        review = c.execute("SELECT COUNT(*) FROM documents WHERE manual_review=1").fetchone()[0]
        total = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        ai_rows = c.execute(
            "SELECT ai_decision_json FROM documents WHERE ai_decision_json IS NOT NULL"
        ).fetchall()
    ai = {
        "decisions": 0,
        "routing_agreements": 0,
        "routing_disagreements": 0,
        "abstentions": 0,
        "manual_review_raised": 0,
        "ai_agreement_rate": None,
    }
    for (raw,) in ai_rows:
        try:
            d = json.loads(raw)
        except Exception:
            continue
        if d.get("status") in (None, "disabled", "stale_after_correction"):
            continue
        ai["decisions"] += 1
        routing = d.get("routing") or {}
        if routing.get("agreement") is True:
            ai["routing_agreements"] += 1
        elif routing.get("agreement") is False:
            ai["routing_disagreements"] += 1
        if routing.get("abstain") or (d.get("document_type") or {}).get("abstain"):
            ai["abstentions"] += 1
        if d.get("manual_review_raised"):
            ai["manual_review_raised"] += 1
    judged = ai["routing_agreements"] + ai["routing_disagreements"]
    if judged:
        ai["ai_agreement_rate"] = round(ai["routing_agreements"] / judged, 4)
    return {"total": total, "by_status": by_status, "manual_review": review, "ai": ai}


def documents_by_invoice(invoice_number: str, exclude_id: str | None = None) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM documents WHERE invoice_number=? AND id!=?",
            (invoice_number, exclude_id or ""),
        ).fetchall()
    return [_row(r) for r in rows]


def invoice_numbers(exclude_id: str | None = None) -> set:
    with conn() as c:
        rows = c.execute(
            "SELECT DISTINCT invoice_number FROM documents "
            "WHERE invoice_number IS NOT NULL AND id!=?",
            (exclude_id or "",),
        ).fetchall()
    return {r[0] for r in rows}


def history(doc_id: str) -> list[dict]:
    """Processing + correction audit trail for one document, oldest first."""
    with conn() as c:
        rows = c.execute(
            "SELECT event, detail, created_at FROM processing_history "
            "WHERE document_id=? ORDER BY id",
            (doc_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def _row(r) -> dict:
    d = dict(r)
    for src, dst in (
        ("result_json", "result"),
        ("validation_errors", "errors"),
        ("processing_meta", "meta"),
        ("ai_decision_json", "ai_decision"),
    ):
        d[dst] = json.loads(d.pop(src)) if d.get(src) else None
    d["manual_review"] = bool(d["manual_review"])
    return d


def iter_documents(page: int = 500):
    """Yield every document (newest first) page by page — export of
    thousands of rows without loading them all into memory."""
    offset = 0
    while True:
        rows = list_documents(limit=page, offset=offset)
        if not rows:
            return
        yield from rows
        offset += len(rows)


def delete_document(doc_id: str) -> None:
    with _lock, conn() as c:
        c.execute("DELETE FROM processing_history WHERE document_id=?", (doc_id,))
        c.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def delete_documents(ids: list[str]) -> list[dict]:
    """Delete the given documents + history; return the deleted rows
    (id/filename) so the caller can remove stored originals."""
    deleted = documents_by_ids(ids)
    if not deleted:
        return []
    with _lock, conn() as c:
        for i in range(0, len(ids), 500):
            chunk = ids[i : i + 500]
            marks = ",".join("?" * len(chunk))
            c.execute(f"DELETE FROM processing_history WHERE document_id IN ({marks})", chunk)
            c.execute(f"DELETE FROM documents WHERE id IN ({marks})", chunk)
    return [{"id": d["id"], "filename": d["filename"]} for d in deleted]


def delete_all_documents() -> list[dict]:
    """Clear every record (documents + history); return deleted rows."""
    with conn() as c:
        rows = [
            {"id": r[0], "filename": r[1]} for r in c.execute("SELECT id, filename FROM documents")
        ]
    with _lock, conn() as c:
        c.execute("DELETE FROM processing_history")
        c.execute("DELETE FROM documents")
    return rows


def dynamic_field_names(ids: list[str] | None = None) -> list[str]:
    """Sorted union of dynamic (extra) field names across documents —
    CSV export columns are built from this so every field a document
    actually has gets a column, blank where a document lacks it."""
    names = set()
    with conn() as c:
        if ids is None:
            rows = c.execute(
                "SELECT result_json FROM documents WHERE result_json IS NOT NULL"
            ).fetchall()
        else:
            rows = []
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                marks = ",".join("?" * len(chunk))
                rows += c.execute(
                    f"SELECT result_json FROM documents WHERE id IN ({marks})"
                    " AND result_json IS NOT NULL",
                    chunk,
                ).fetchall()
    for (raw,) in rows:
        try:
            names.update((json.loads(raw).get("extra_fields") or {}).keys())
        except Exception:
            continue
    return sorted(names)


def record_audit(event: str, ip: str | None = None, detail: str | None = None) -> None:
    """Security audit trail (auth failures, destructive actions, exports).
    Callers must pass counts/codes only — never keys or document content."""
    with _lock, conn() as c:
        c.execute(
            "INSERT INTO audit_log(event,ip,detail,created_at) VALUES(?,?,?,?)",
            (event, ip, (detail or "")[:500], _now()),
        )


def audit_events(limit: int = 100) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT event, ip, detail, created_at FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def documents_by_hash(content_hash: str, exclude_id: str | None = None) -> list[dict]:
    with conn() as c:
        rows = c.execute(
            "SELECT id, filename, status FROM documents WHERE content_hash=? AND id!=?",
            (content_hash, exclude_id or ""),
        ).fetchall()
    return [dict(r) for r in rows]

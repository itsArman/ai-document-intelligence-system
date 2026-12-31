"""Storage: SQLite by default, PostgreSQL via DATABASE_URL (optional).

SQLite (WAL) is the zero-hassle default. Set
``DATABASE_URL=postgresql://user:pass@host/db`` plus the optional
``psycopg[binary]`` package (backend/requirements-optional.txt) to run on
PostgreSQL instead; the same schema/queries are used (``?`` placeholders
are translated). Also holds the persistent job queue (jobs survive a
restart), per-page OCR cache (large-PDF resume), and document embeddings
for semantic search. ``init_db`` is idempotent and migrates in place.
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import UTC, datetime

DB_PATH = os.getenv("DATABASE_PATH", os.path.join(os.path.dirname(__file__), "..", "data.db"))
DATABASE_URL = os.getenv("DATABASE_URL", "")
_lock = threading.RLock()  # reentrant: tests may hold it to pause workers
_wal_lock = threading.Lock()
_wal_paths: set[str] = set()  # WAL is persistent per DB file: set it once per path
MAX_JOB_ATTEMPTS = 3  # poison-pill cap: attempts >= this dead-letters (BUG-10)


def is_postgres() -> bool:
    return DATABASE_URL.startswith(("postgresql://", "postgres://"))


class _PgConn:
    """Minimal psycopg wrapper exposing the sqlite3 bits this module uses:
    execute/executemany with ``?`` placeholders, context-manager commit."""

    def __init__(self, url: str):
        import psycopg
        from psycopg.rows import dict_row

        self._c = psycopg.connect(url, row_factory=dict_row)

    def execute(self, sql, params=()):
        return self._c.execute(sql.replace("?", "%s"), tuple(params))

    def executemany(self, sql, seq):
        cur = self._c.cursor()
        cur.executemany(sql.replace("?", "%s"), [tuple(x) for x in seq])
        return cur

    def executescript(self, script):
        for stmt in script.split(";"):
            if stmt.strip():
                self._c.execute(stmt)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type:
            self._c.rollback()
        else:
            self._c.commit()
        self._c.close()
        return False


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
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, document_id TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'process',
  status TEXT NOT NULL DEFAULT 'queued',  -- queued|processing|done|failed
  attempts INTEGER NOT NULL DEFAULT 0, worker TEXT, error TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS page_cache (
  document_id TEXT NOT NULL, page INTEGER NOT NULL, text TEXT NOT NULL,
  created_at TEXT NOT NULL, PRIMARY KEY(document_id, page));
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def conn():
    if is_postgres():
        return _PgConn(DATABASE_URL)
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    # PERF-03: journal_mode=WAL is persistent in the DB file, so running
    # the PRAGMA on every connection was pure overhead (and a lock
    # round-trip). Set it once per DB path per process instead.
    path_key = os.path.abspath(DB_PATH)
    if path_key not in _wal_paths:
        with _wal_lock:
            if path_key not in _wal_paths:
                c.execute("PRAGMA journal_mode=WAL")
                _wal_paths.add(path_key)
    c.execute("PRAGMA busy_timeout=30000")
    return c


def _columns(c, table: str) -> set:
    if is_postgres():
        return {
            r["column_name"]
            for r in c.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name=?",
                (table,),
            )
        }
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})")}  # nosec B608 - table is an internal literal, never user input


def init_db() -> None:
    """Create tables/indexes if needed; migrate older databases in place."""
    if not is_postgres():
        os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    schema = SCHEMA
    if is_postgres():  # AUTOINCREMENT is SQLite spelling
        schema = schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
    with _lock, conn() as c:
        c.executescript(schema)
        cols = _columns(c, "documents")
        if "invoice_number" not in cols:  # migration from the first MVP schema
            c.execute("ALTER TABLE documents ADD COLUMN invoice_number TEXT")
            for row in c.execute(
                "SELECT id, result_json FROM documents WHERE result_json IS NOT NULL"
            ):
                try:
                    number = json.loads(row["result_json"]).get("invoice_number")
                except Exception:
                    number = None
                if number:
                    c.execute(
                        "UPDATE documents SET invoice_number=? WHERE id=?", (number, row["id"])
                    )
        if "ai_decision_json" not in cols:  # migration: Articul8 advisory layer
            c.execute("ALTER TABLE documents ADD COLUMN ai_decision_json TEXT")
        if "content_hash" not in cols:  # migration: duplicate-content guard
            c.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        # migration: multi-invoice parts + semantic-search embedding
        for col, ddl in (
            ("parent_id", "ALTER TABLE documents ADD COLUMN parent_id TEXT"),
            ("part_index", "ALTER TABLE documents ADD COLUMN part_index INTEGER DEFAULT 1"),
            ("part_total", "ALTER TABLE documents ADD COLUMN part_total INTEGER DEFAULT 1"),
            ("embedding_json", "ALTER TABLE documents ADD COLUMN embedding_json TEXT"),
        ):
            if col not in cols:
                c.execute(ddl)
        c.execute("CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_documents_invoice ON documents(invoice_number)")


def _history(c, doc_id: str, event: str, detail: str | None = None) -> None:
    c.execute(
        "INSERT INTO processing_history(document_id,event,detail,created_at) VALUES(?,?,?,?)",
        (doc_id, event, detail, _now()),
    )


def create_document(
    filename: str,
    size: int,
    parent_id: str | None = None,
    part_index: int = 1,
    part_total: int = 1,
) -> str:
    doc_id, now = str(uuid.uuid4()), _now()
    with _lock, conn() as c:
        c.execute(
            "INSERT INTO documents(id,filename,file_type,size_bytes,parent_id,"
            "part_index,part_total,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                doc_id,
                filename,
                os.path.splitext(filename)[1].lower(),
                size,
                parent_id,
                part_index,
                part_total,
                now,
                now,
            ),
        )
        _history(c, doc_id, "queued")
    return doc_id


def update_document(doc_id: str, **kw) -> None:
    """Update fields, keep invoice_number column in sync, record history.

    ``_record_history=False`` skips the history row (embedding backfill:
    PERF-03, an embedding write is not a user-visible state change).
    """
    record_history = kw.pop("_record_history", True)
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
        "parent_id",
        "part_index",
        "part_total",
        "embedding_json",
    }
    kw = {k: v for k, v in kw.items() if k in allowed}
    kw["updated_at"] = _now()
    cols = ", ".join(f"{k}=?" for k in kw)
    with _lock, conn() as c:
        cur = c.execute(f"UPDATE documents SET {cols} WHERE id=?", (*kw.values(), doc_id))  # nosec B608 - column names allow-listed above, values parameterised
        # A worker finishing after the document was deleted (clear-all)
        # must not recreate it or leave orphan history behind.
        if cur.rowcount and record_history:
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
            for r in c.execute(f"SELECT * FROM documents WHERE id IN ({marks})", chunk):  # nosec B608 - marks are ? placeholders only, values parameterised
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
            "id, filename, status, size_bytes, content_hash, parent_id, part_index, "
            "part_total, result_json, "
            "validation_errors, manual_review, error, processing_meta, created_at, updated_at"
        )
    )
    sql = f"SELECT {cols} FROM documents"  # nosec B608 - cols is a fixed literal, filters parameterised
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
    sql = "SELECT COUNT(*) AS n FROM documents"
    if where:
        sql += " WHERE " + " AND ".join(where)
    with conn() as c:
        return c.execute(sql, params).fetchone()["n"]


def stats() -> dict:
    """Aggregate counts for the dashboard / stats endpoint.

    Includes advisory-AI (Articul8) agreement statistics when decisions
    exist; ``ai_agreement_rate`` is None until at least one routing
    decision has an agreement value (never a fabricated 0/100%).
    """
    with conn() as c:
        by_status = {
            r["status"]: r["n"]
            for r in c.execute("SELECT status, COUNT(*) AS n FROM documents GROUP BY status")
        }
        review = c.execute("SELECT COUNT(*) AS n FROM documents WHERE manual_review=1").fetchone()[
            "n"
        ]
        total = c.execute("SELECT COUNT(*) AS n FROM documents").fetchone()["n"]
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
    for row in ai_rows:
        raw = row["ai_decision_json"]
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
    """Same invoice number, case/whitespace-insensitive (BUG-07):
    'inv-1', ' INV-1 ' and 'Inv-1' are the same invoice."""
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM documents WHERE UPPER(TRIM(invoice_number))=UPPER(TRIM(?)) AND id!=?",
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
    # BUG-03: rows are dict-like on BOTH backends (sqlite3.Row and
    # psycopg dict_row); r[0] raised KeyError: 0 on PostgreSQL.
    return {r["invoice_number"] for r in rows}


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
    d["has_embedding"] = bool(d.pop("embedding_json", None))
    return d


def iter_documents(page: int = 500):
    """Yield every document (newest first) page by page — export of
    thousands of rows without loading them all into memory.

    PERF-03: keyset (cursor) pagination on (created_at, id) instead of
    OFFSET, so page N costs the same as page 1 and rows inserted during
    an export cannot shift/duplicate already-yielded rows.
    """
    cursor_created, cursor_id = None, None
    while True:
        with conn() as c:
            if cursor_created is None:
                rows = c.execute(
                    "SELECT * FROM documents ORDER BY created_at DESC, id DESC LIMIT ?",
                    (page,),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM documents WHERE created_at < ? "
                    "OR (created_at = ? AND id < ?) "
                    "ORDER BY created_at DESC, id DESC LIMIT ?",
                    (cursor_created, cursor_created, cursor_id, page),
                ).fetchall()
        if not rows:
            return
        docs = [_row(r) for r in rows]
        yield from docs
        cursor_created, cursor_id = docs[-1]["created_at"], docs[-1]["id"]
        if len(docs) < page:
            return


def delete_document(doc_id: str) -> None:
    with _lock, conn() as c:
        c.execute("DELETE FROM processing_history WHERE document_id=?", (doc_id,))
        c.execute("DELETE FROM jobs WHERE document_id=?", (doc_id,))
        c.execute("DELETE FROM page_cache WHERE document_id=?", (doc_id,))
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
            c.execute(f"DELETE FROM processing_history WHERE document_id IN ({marks})", chunk)  # nosec B608 - ? placeholders only
            c.execute(f"DELETE FROM jobs WHERE document_id IN ({marks})", chunk)  # nosec B608 - ? placeholders only
            c.execute(f"DELETE FROM page_cache WHERE document_id IN ({marks})", chunk)  # nosec B608 - ? placeholders only
            c.execute(f"DELETE FROM documents WHERE id IN ({marks})", chunk)  # nosec B608 - ? placeholders only
    return [
        {"id": d["id"], "filename": d["filename"], "parent_id": d.get("parent_id")} for d in deleted
    ]


def delete_all_documents() -> list[dict]:
    """Clear every record (documents + history); return deleted rows."""
    with conn() as c:
        rows = [
            {"id": r["id"], "filename": r["filename"], "parent_id": r["parent_id"]}
            for r in c.execute("SELECT id, filename, parent_id FROM documents")
        ]
    with _lock, conn() as c:
        c.execute("DELETE FROM processing_history")
        c.execute("DELETE FROM jobs")
        c.execute("DELETE FROM page_cache")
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
                    f"SELECT result_json FROM documents WHERE id IN ({marks})"  # nosec B608 - ? placeholders only
                    " AND result_json IS NOT NULL",
                    chunk,
                ).fetchall()
    for row in rows:
        raw = row["result_json"]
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


# --- Persistent job queue ---------------------------------------------------
# Jobs live in the DB, not only in a thread pool: a restart recovers
# queued/processing jobs instead of losing them. Redis/RQ is an optional
# scale-out profile (docker-compose --profile scale); this table is the
# zero-hassle default with the same claim/finish semantics.


def enqueue_job(doc_id: str, kind: str = "process") -> str:
    job_id, now = str(uuid.uuid4()), _now()
    with _lock, conn() as c:
        c.execute(
            "INSERT INTO jobs(id,document_id,kind,created_at,updated_at) VALUES(?,?,?,?,?)",
            (job_id, doc_id, kind, now, now),
        )
    return job_id


def claim_job(worker: str, document_id: str | None = None) -> dict | None:
    """Atomically claim the oldest queued job (single-process workers).
    ``document_id`` scopes the claim (tests / targeted retry)."""
    with _lock, conn() as c:
        if document_id:
            row = c.execute(
                "SELECT * FROM jobs WHERE status='queued' AND document_id=? "
                "AND attempts < ? ORDER BY created_at LIMIT 1",
                (document_id, MAX_JOB_ATTEMPTS),
            ).fetchone()
        else:
            # Fast formats first: PDFs/spreadsheets must not wait behind
            # slow OCR image jobs in the queue.
            row = c.execute(
                "SELECT j.* FROM jobs j JOIN documents d ON d.id=j.document_id "
                "WHERE j.status='queued' AND j.attempts < ? ORDER BY "
                "CASE WHEN d.file_type IN ('.jpg','.jpeg','.png','.tiff','.tif') "
                "THEN 1 ELSE 0 END, j.created_at LIMIT 1",
                (MAX_JOB_ATTEMPTS,),
            ).fetchone()
        if not row:
            return None
        job = dict(row)
        cur = c.execute(
            "UPDATE jobs SET status='processing', worker=?, attempts=attempts+1, "
            "updated_at=? WHERE id=? AND status='queued'",
            (worker, _now(), job["id"]),
        )
        if not cur.rowcount:
            return None
        job["status"] = "processing"
        return job


def finish_job(job_id: str, ok: bool, error: str | None = None) -> None:
    with _lock, conn() as c:
        c.execute(
            "UPDATE jobs SET status=?, error=?, updated_at=? WHERE id=?",
            ("done" if ok else "failed", (error or "")[:500] or None, _now(), job_id),
        )


def recover_jobs() -> int:
    """Startup recovery: processing jobs (crashed/restarted) go back to
    queued; documents left queued/processing without a live job get one.
    Returns how many jobs were recovered/created."""
    recovered = 0
    with _lock, conn() as c:
        # BUG-10 dead-letter: a job that already burned MAX_JOB_ATTEMPTS
        # claims (poison pill / crash loop) is failed for good instead of
        # being requeued forever; its document is marked failed so the
        # orphan sweep below does not resurrect it.
        dead = c.execute(
            "SELECT id, document_id FROM jobs WHERE status IN ('queued','processing') "
            "AND attempts >= ?",
            (MAX_JOB_ATTEMPTS,),
        ).fetchall()
        for row in dead:
            c.execute(
                "UPDATE jobs SET status='failed', worker=NULL, "
                "error='dead-letter: exceeded max attempts', updated_at=? WHERE id=?",
                (_now(), row["id"]),
            )
            c.execute(
                "UPDATE documents SET status='failed', "
                "error='PROCESSING_FAILED: exceeded max attempts (dead-letter)', "
                "updated_at=? WHERE id=? AND status IN ('queued','processing')",
                (_now(), row["document_id"]),
            )
        cur = c.execute(
            "UPDATE jobs SET status='queued', worker=NULL, updated_at=? WHERE status='processing'",
            (_now(),),
        )
        recovered += cur.rowcount or 0
        orphans = c.execute(
            "SELECT d.id FROM documents d WHERE d.status IN ('queued','processing') "
            "AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.document_id=d.id "
            "AND j.status IN ('queued','processing'))"
        ).fetchall()
        for row in orphans:
            c.execute(
                "INSERT INTO jobs(id,document_id,kind,created_at,updated_at) VALUES(?,?,?,?,?)",
                (str(uuid.uuid4()), row["id"], "process", _now(), _now()),
            )
            recovered += 1
    return recovered


def job_stats() -> dict:
    with conn() as c:
        return {
            r["status"]: r["n"]
            for r in c.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")
        }


# --- Per-page OCR cache (large scanned PDF resume/retry) --------------------


def save_page_text(doc_id: str, page: int, text: str) -> None:
    with _lock, conn() as c:
        if is_postgres():
            c.execute(
                "INSERT INTO page_cache(document_id,page,text,created_at) VALUES(?,?,?,?) "
                "ON CONFLICT(document_id,page) DO UPDATE SET text=EXCLUDED.text",
                (doc_id, page, text, _now()),
            )
        else:
            c.execute(
                "INSERT OR REPLACE INTO page_cache(document_id,page,text,created_at) "
                "VALUES(?,?,?,?)",
                (doc_id, page, text, _now()),
            )


def cached_pages(doc_id: str) -> dict[int, str]:
    with conn() as c:
        return {
            r["page"]: r["text"]
            for r in c.execute("SELECT page, text FROM page_cache WHERE document_id=?", (doc_id,))
        }


def clear_page_cache(doc_id: str) -> None:
    with _lock, conn() as c:
        c.execute("DELETE FROM page_cache WHERE document_id=?", (doc_id,))


# --- Embeddings (semantic search) -------------------------------------------


def set_embedding(doc_id: str, vector: list[float]) -> None:
    update_document(
        doc_id,
        embedding_json=json.dumps([round(float(x), 6) for x in vector]),
        _record_history=False,
    )


def embeddings() -> dict[str, list[float]]:
    with conn() as c:
        out = {}
        for r in c.execute(
            "SELECT id, embedding_json FROM documents WHERE embedding_json IS NOT NULL"
        ):
            try:
                out[r["id"]] = json.loads(r["embedding_json"])
            except Exception:
                continue
        return out


def search_candidates(
    q: str = "",
    invoice_number: str | None = None,
    supplier: str | None = None,
    currency: str | None = None,
    limit: int = 20000,
) -> list[dict]:
    """SQL prefilter for /search (GAP-02): completed documents only,
    narrowed in SQL by invoice number (indexed column, case-insensitive)
    and by LIKE over extracted_text/result_json for the keyword, supplier
    and currency, so Python-side structured filtering/ranking only ever
    touches plausible rows instead of the newest 5,000 documents.
    Exact structured checks still happen in the caller (LIKE is a
    superset filter: it may over-match, never under-match, because the
    searched strings appear verbatim in result_json/extracted_text).
    """
    like = "ILIKE" if is_postgres() else "LIKE"
    where = ["status='completed'"]
    params: list = []
    if invoice_number:
        where.append("UPPER(TRIM(invoice_number))=UPPER(TRIM(?))")
        params.append(invoice_number)
    for term in (q, supplier, currency):
        if term:
            where.append(
                f"(extracted_text {like} ? ESCAPE '\\' OR result_json {like} ? ESCAPE '\\')"  # nosec B608 - like is a fixed keyword, values parameterised
            )
            needle = "%" + term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            params += [needle, needle]
    sql = (
        "SELECT * FROM documents WHERE "
        + " AND ".join(where)  # nosec B608 - fixed clauses, values parameterised
        + " ORDER BY created_at DESC, id DESC LIMIT ?"
    )
    with conn() as c:
        return [_row(r) for r in c.execute(sql, (*params, limit))]


def siblings(parent_id: str) -> list[dict]:
    """All parts sharing one source file (parent_id = first part's id)."""
    with conn() as c:
        rows = c.execute(
            "SELECT * FROM documents WHERE id=? OR parent_id=? ORDER BY part_index",
            (parent_id, parent_id),
        ).fetchall()
    return [_row(r) for r in rows]

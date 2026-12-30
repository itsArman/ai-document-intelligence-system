"""AI-Powered Document Intelligence System — FastAPI backend.

Background processing via FastAPI BackgroundTasks + job status in DB (polling).
Scale-up path documented in README/docs_architecture.md: Redis/BullMQ or
Celery workers, PostgreSQL, vector DB, object storage.

Security (env-configured, see .env.example):
- Optional API-key auth: set API_KEY to require an ``X-API-Key`` header on
  every endpoint except /health and /ready. Off by default for local demo.
- CORS allow-list via CORS_ORIGINS (comma-separated), localhost by default.
- Upload limits: MAX_UPLOAD_MB per file, MAX_FILES_PER_UPLOAD per request,
  extension allow-list, magic-byte sniffing in the processing layer,
  sanitised filenames, stored files named by document id only.
- Simple per-IP rate limit (RATE_LIMIT_PER_MINUTE), security headers,
  structured errors, no stack traces or internal details in responses.
"""

import csv
import io
import json
import logging
import os
import re
import time
import uuid
from collections import defaultdict, deque

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import db, llm_local
from .ai_decision import run_ai_decisions
from .articul8_client import get_client as get_articul8_client
from .extraction import extract_invoice
from .processing import SUPPORTED, ProcessingError, ocr_available, ocr_engine_name, process_document
from .validation import cross_verify, needs_review, validate

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
log = logging.getLogger("docintel.api")

API_KEY = os.getenv("API_KEY", "")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
MAX_FILES = int(os.getenv("MAX_FILES_PER_UPLOAD", "50"))
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "240"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(os.path.dirname(__file__), "..", "uploads"))
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]

app = FastAPI(
    title="Document Intelligence API",
    version="1.1.0",
    description="Upload invoices (PDF/JPG/PNG/TIFF/XLSX/XLS/CSV), extract "
    "structured fields, validate, search and correct. Missing "
    "fields are null, never invented; uncertain records are "
    "flagged MANUAL_REVIEW_REQUIRED.",
    openapi_tags=[
        {"name": "health", "description": "Liveness and readiness"},
        {"name": "documents", "description": "Upload, status, results, correction, export"},
        {"name": "search", "description": "Keyword and semantic (TF-IDF) search"},
    ],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["*"],
)
db.init_db()

_hits: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Request id, basic rate limit, security headers. No sensitive logging."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    if request.url.path not in ("/health", "/ready") and RATE_LIMIT > 0:
        ip = request.client.host if request.client else "unknown"
        now = time.time()
        window = _hits[ip]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= RATE_LIMIT:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": {
                        "code": "RATE_LIMITED",
                        "message": "too many requests, retry shortly",
                    }
                },
            )
        window.append(now)
    response = await call_next(request)
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def require_api_key(x_api_key: str | None = Header(default=None)):
    """Enforce X-API-Key only when API_KEY is configured (demo default: off)."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(
            401, {"code": "UNAUTHORIZED", "message": "valid X-API-Key header required"}
        )


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


def sanitise_filename(name: str | None) -> str:
    """Basename only, safe characters; prevents path traversal via filename."""
    base = os.path.basename((name or "document").replace("\\", "/"))
    base = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(" .") or "document"
    return base[:180]


def _stored_path(doc_id: str, filename: str) -> str:
    return os.path.join(UPLOAD_DIR, doc_id + os.path.splitext(filename)[1].lower())


def run_job(doc_id: str, filename: str, data: bytes) -> None:
    """Background job: process -> extract -> validate -> cross-verify -> store."""
    db.update_document(doc_id, status="processing")
    try:
        text, meta = process_document(filename, data)
        result = extract_invoice(text)
        errors = validate(result, db.invoice_numbers(exclude_id=doc_id))
        number = result.get("invoice_number")
        if number:  # PDF-PDF / PDF-Excel cross-verification, same invoice no.
            for other in db.documents_by_invoice(number, exclude_id=doc_id):
                if other.get("result"):
                    errors += cross_verify(other["result"], result)
        # Deterministic rules decide first; Articul8 Bivia is an advisory
        # second opinion that can only raise manual review, never clear it.
        rule_review = needs_review(result, errors)
        ai_decision = run_ai_decisions(
            get_articul8_client(), result, errors, meta, text, rule_review
        )
        manual = rule_review or ai_decision["manual_review_raised"]
        db.update_document(
            doc_id,
            status="completed",
            extracted_text=text,
            result_json=json.dumps(result),
            validation_errors=json.dumps(errors),
            manual_review=int(manual),
            processing_meta=json.dumps(meta),
            ai_decision_json=json.dumps(ai_decision),
            error=None,
        )
        routing = ai_decision.get("routing") or {}
        db.record_event(
            doc_id,
            "ai_decision",
            json.dumps(
                {
                    "status": ai_decision["status"],
                    "routing": routing.get("value"),
                    "probability": routing.get("probability"),
                    "abstain": routing.get("abstain"),
                    "agreement": routing.get("agreement"),
                    "document_type": (ai_decision.get("document_type") or {}).get("value"),
                    "manual_review_raised": ai_decision["manual_review_raised"],
                }
            ),
        )
        log.info(
            "job completed doc=%s manual_review=%s errors=%d ai_status=%s",
            doc_id,
            manual,
            len(errors),
            ai_decision["status"],
        )
    except ProcessingError as e:
        db.update_document(doc_id, status="failed", error=str(e))
        log.warning("job failed doc=%s error=%s", doc_id, e)
    except Exception:
        log.exception("job crashed doc=%s", doc_id)
        db.update_document(
            doc_id, status="failed", error="INTERNAL_ERROR: processing failed unexpectedly"
        )


@app.get("/health", tags=["health"], summary="Liveness + OCR engine")
def health():
    articul8 = get_articul8_client()
    return {
        "status": "ok",
        "ocr_available": ocr_available(),
        "ocr_engine": ocr_engine_name(),
        "auth_enabled": bool(API_KEY),
        # Advisory AI layer state only — the key itself is never exposed.
        "articul8_enabled": articul8.active,
        "articul8_configured": articul8.configured,
        "articul8_circuit": articul8.circuit_state(),
        "llm_fallback_enabled": llm_local.enabled(),
        "llm_model": llm_local.model_name() if llm_local.enabled() else None,
    }


@app.get("/ready", tags=["health"], summary="Readiness (DB reachable)")
def ready():
    try:
        db.stats()
        return {"status": "ready", "ocr_available": ocr_available()}
    except Exception:
        raise _error(503, "NOT_READY", "database is not reachable") from None


@app.post(
    "/documents/upload",
    status_code=202,
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Upload one or more documents (background processing)",
)
async def upload(background: BackgroundTasks, files: list[UploadFile] = File(...)):
    if not files:
        raise _error(400, "NO_FILES", "at least one file is required")
    if len(files) > MAX_FILES:
        raise _error(400, "TOO_MANY_FILES", f"max {MAX_FILES} files per upload, got {len(files)}")
    prepared = []
    for f in files:  # validate everything before creating any document
        filename = sanitise_filename(f.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED:
            raise _error(
                400, "UNSUPPORTED_TYPE", f"{filename}: supported types are {sorted(SUPPORTED)}"
            )
        data = await f.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise _error(
                413,
                "FILE_TOO_LARGE",
                f"{filename}: exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
            )
        if not data:
            raise _error(400, "EMPTY_FILE", f"{filename}: file is empty")
        prepared.append((filename, data))
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    created = []
    for filename, data in prepared:
        doc_id = db.create_document(filename, len(data))
        with open(_stored_path(doc_id, filename), "wb") as fh:
            fh.write(data)
        background.add_task(run_job, doc_id, filename, data)
        created.append({"id": doc_id, "filename": filename, "status": "queued"})
    return {"documents": created}


@app.get(
    "/documents",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="List documents (paginated, filterable)",
)
def documents(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, pattern="^(queued|processing|completed|failed)$"),
    manual_review: bool | None = None,
):
    return {
        "total": db.count_documents(status, manual_review),
        "limit": limit,
        "offset": offset,
        "documents": db.list_documents(limit, offset, status, manual_review),
    }


@app.get(
    "/stats",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Aggregate document counts",
)
def stats():
    return db.stats()


@app.get(
    "/documents/{doc_id}/status",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Processing status (polling)",
)
def status(doc_id: str):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    return {
        "id": d["id"],
        "status": d["status"],
        "manual_review": d["manual_review"],
        "error": d["error"],
    }


@app.get(
    "/documents/{doc_id}",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Full document result",
)
def document(doc_id: str):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    return d


@app.get(
    "/documents/{doc_id}/history",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Processing + correction audit history",
)
def document_history(doc_id: str):
    if not db.get_document(doc_id):
        raise _error(404, "NOT_FOUND", "document not found")
    return {"document_id": doc_id, "history": db.history(doc_id)}


CORRECTABLE = {
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "customer_name",
    "subtotal",
    "tax",
    "total",
    "currency",
}
NUMERIC_FIELDS = {"subtotal", "tax", "total"}


class Correction(BaseModel):
    field: str = Field(examples=["total"])
    value: object = Field(examples=[220.00])


@app.patch(
    "/documents/{doc_id}/correct",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Manually correct a field (re-validates, audit-logged)",
)
def correct(doc_id: str, body: Correction):
    if body.field not in CORRECTABLE:
        raise _error(400, "FIELD_NOT_CORRECTABLE", f"field must be one of {sorted(CORRECTABLE)}")
    value = body.value
    if body.field in NUMERIC_FIELDS and value is not None:
        try:
            value = round(float(value), 2)
        except (TypeError, ValueError):
            raise _error(400, "INVALID_VALUE", f"{body.field} must be a number") from None
    d = db.get_document(doc_id)
    if not d or not d.get("result"):
        raise _error(404, "NOT_FOUND", "no result to correct")
    result = d["result"]
    old = result.get(body.field)
    result[body.field] = value
    if "_field_meta" in result and body.field in result["_field_meta"]:
        result["_field_meta"][body.field] = {
            "value": value,
            "confidence": 1.0,
            "source": "manual_correction",
        }
    errors = validate(result, db.invoice_numbers(exclude_id=doc_id))
    # The advisory AI decision described the pre-correction values; mark it
    # stale rather than presenting it as current (reprocess to re-run it).
    stale_ai = None
    if d.get("ai_decision"):
        stale_ai = json.dumps(
            {
                **d["ai_decision"],
                "status": "stale_after_correction",
                "manual_review_raised": False,
            }
        )
    db.update_document(
        doc_id,
        result_json=json.dumps(result),
        validation_errors=json.dumps(errors),
        manual_review=int(needs_review(result, errors)),
        ai_decision_json=stale_ai,
    )
    db.record_event(
        doc_id, "correction", json.dumps({"field": body.field, "from": old, "to": value})
    )
    return db.get_document(doc_id)


@app.post(
    "/documents/{doc_id}/reprocess",
    status_code=202,
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Reprocess a document from its stored original file",
)
def reprocess(doc_id: str, background: BackgroundTasks):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    path = _stored_path(doc_id, d["filename"])
    if not os.path.exists(path):  # legacy MVP naming fallback
        legacy = os.path.join(UPLOAD_DIR, doc_id + "_" + d["filename"])
        path = legacy if os.path.exists(legacy) else path
    if not os.path.exists(path):
        raise _error(410, "ORIGINAL_GONE", "original file no longer available")
    with open(path, "rb") as fh:
        data = fh.read()
    db.update_document(doc_id, status="queued", error=None)
    background.add_task(run_job, doc_id, d["filename"], data)
    return {"id": doc_id, "status": "queued"}


@app.get(
    "/export",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Export completed results as JSON or CSV",
)
def export(format: str = Query("json", pattern="^(json|csv)$")):
    docs = [d for d in db.list_documents(limit=5000) if d["status"] == "completed"]
    rows = []
    for d in docs:
        r = d.get("result") or {}
        rows.append(
            {
                "document_id": d["id"],
                "filename": d["filename"],
                "invoice_number": r.get("invoice_number"),
                "invoice_date": r.get("invoice_date"),
                "supplier_name": r.get("supplier_name"),
                "customer_name": r.get("customer_name"),
                "subtotal": r.get("subtotal"),
                "tax": r.get("tax"),
                "total": r.get("total"),
                "currency": r.get("currency"),
                "manual_review": d["manual_review"],
                "validation_errors": [e["code"] for e in (d.get("errors") or [])],
                "ai_routing": ((d.get("ai_decision") or {}).get("routing") or {}).get("value"),
                "ai_probability": ((d.get("ai_decision") or {}).get("routing") or {}).get(
                    "probability"
                ),
                "ai_agreement": ((d.get("ai_decision") or {}).get("routing") or {}).get(
                    "agreement"
                ),
                "ai_document_type": ((d.get("ai_decision") or {}).get("document_type") or {}).get(
                    "value"
                ),
            }
        )
    if format == "json":
        return {"count": len(rows), "results": rows}
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=list(rows[0].keys())
        if rows
        else ["document_id", "filename", "invoice_number", "total"],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({**row, "validation_errors": ";".join(row["validation_errors"])})
    return PlainTextResponse(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=invoice-results.csv"},
    )


@app.get(
    "/search",
    tags=["search"],
    dependencies=[Depends(require_api_key)],
    summary="Keyword or semantic (TF-IDF) search over completed documents",
)
def search(
    q: str = Query(..., min_length=1, max_length=200),
    mode: str = Query("keyword", pattern="^(keyword|semantic)$"),
):
    docs = [d for d in db.list_documents(limit=5000) if d["status"] == "completed"]
    if mode == "semantic" and docs:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        corpus = [
            (d.get("extracted_text") or "") + " " + json.dumps(d.get("result") or {}) for d in docs
        ]
        try:
            matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus + [q])
            sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
            ranked = sorted(zip(docs, sims, strict=True), key=lambda x: -x[1])
            return {
                "mode": "semantic_tfidf",
                "results": [
                    {"document": d, "score": round(float(s), 4)} for d, s in ranked if s > 0
                ],
            }
        except ValueError:
            pass  # empty vocabulary -> keyword fallback
    ql = q.lower()
    hits = [
        d
        for d in docs
        if ql in (d.get("extracted_text") or "").lower()
        or ql in json.dumps(d.get("result") or {}).lower()
    ]
    return {"mode": "keyword", "results": [{"document": d, "score": None} for d in hits]}

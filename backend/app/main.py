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
from concurrent.futures import ThreadPoolExecutor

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
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import db, llm_local
from .ai_decision import run_ai_decisions
from .articul8_client import get_client as get_articul8_client
from .extraction import extract_invoice
from .processing import (
    SUPPORTED,
    ProcessingError,
    bangla_ocr_available,
    bangla_ocr_status,
    ocr_available,
    ocr_engine_name,
    process_document,
)
from .validation import cross_verify, needs_review, validate

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
log = logging.getLogger("docintel.api")

API_KEY = os.getenv("API_KEY", "")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
MAX_FILES = int(os.getenv("MAX_FILES_PER_UPLOAD", "2000"))
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "1200"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(os.path.dirname(__file__), "..", "uploads"))
WORKER_CONCURRENCY = max(1, int(os.getenv("WORKER_CONCURRENCY", str(min(4, os.cpu_count() or 2)))))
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
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)
db.init_db()

_executor = ThreadPoolExecutor(max_workers=WORKER_CONCURRENCY, thread_name_prefix="docjob")

_hits: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Request id, basic rate limit, security headers. No sensitive logging."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    if request.url.path not in ("/health", "/ready", "/documents/upload") and RATE_LIMIT > 0:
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


def run_job(doc_id: str, filename: str, data: bytes | None = None) -> None:
    """Background job: process -> extract -> validate -> cross-verify -> store."""
    if db.get_document(doc_id) is None:
        return  # deleted (clear-all) while queued — never recreate it
    db.update_document(doc_id, status="processing")
    try:
        if data is None:  # batch uploads stream to disk; read one file at a time
            with open(_stored_path(doc_id, filename), "rb") as fh:
                data = fh.read()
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
        "bangla_ocr_available": bangla_ocr_available(),
        "bangla_ocr": bangla_ocr_status(),
        "worker_concurrency": WORKER_CONCURRENCY,
        "max_files_per_upload": MAX_FILES,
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
        raise _error(
            400,
            "TOO_MANY_FILES",
            f"max {MAX_FILES} files per upload, got {len(files)}; "
            "split into batches or raise MAX_FILES_PER_UPLOAD",
        )
    # Validate extensions up front; stream each file to disk in chunks so a
    # 2000-file batch never sits in RAM. Oversize files fail that file only.
    prepared = []
    for f in files:
        filename = sanitise_filename(f.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in SUPPORTED:
            raise _error(
                400, "UNSUPPORTED_TYPE", f"{filename}: supported types are {sorted(SUPPORTED)}"
            )
        prepared.append((filename, ext, f))
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    created = []
    for filename, ext, f in prepared:
        doc_id = db.create_document(filename, 0)
        path = _stored_path(doc_id, filename)
        size, too_big = 0, False
        with open(path, "wb") as fh:
            while chunk := await f.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    too_big = True
                    break
                fh.write(chunk)
        if too_big or size == 0:
            os.unlink(path)
            if len(prepared) == 1:  # single-file upload: hard error like before
                db.delete_document(doc_id)
                if too_big:
                    raise _error(
                        413,
                        "FILE_TOO_LARGE",
                        f"{filename}: exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
                    )
                raise _error(400, "EMPTY_FILE", f"{filename}: file is empty")
            db.update_document(
                doc_id,
                status="failed",
                size_bytes=size,
                error="FILE_TOO_LARGE" if too_big else "EMPTY_FILE",
            )
            created.append({"id": doc_id, "filename": filename, "status": "failed"})
            continue
        db.update_document(doc_id, size_bytes=size)
        created.append({"id": doc_id, "filename": filename, "status": "queued", "_ext": ext})
    # Fast formats first so PDFs/spreadsheets don't wait behind slow OCR.
    for item in sorted(
        created, key=lambda c: c.get("_ext") in (".jpg", ".jpeg", ".png", ".tiff", ".tif")
    ):
        if item["status"] == "queued":
            _executor.submit(run_job, item["id"], item["filename"])
    for item in created:
        item.pop("_ext", None)
    return {"documents": created, "count": len(created)}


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


_MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".csv": "text/csv",
}


@app.get(
    "/documents/{doc_id}/original",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Serve the original uploaded file (inline preview/download)",
)
def original(doc_id: str):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    # Path is built from the server-generated id + sanitised extension only;
    # no user-controlled path segment reaches the filesystem.
    path = _stored_path(doc_id, d["filename"])
    if not os.path.exists(path):
        legacy = os.path.join(UPLOAD_DIR, doc_id + "_" + d["filename"])
        path = legacy if os.path.exists(legacy) else path
    if not os.path.exists(path):
        raise _error(410, "ORIGINAL_GONE", "original file no longer available")
    ext = os.path.splitext(d["filename"])[1].lower()
    return FileResponse(
        path,
        media_type=_MEDIA_TYPES.get(ext, "application/octet-stream"),
        filename=d["filename"],
        content_disposition_type="inline",
    )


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
    "due_date",
    "po_number",
    "payment_terms",
    "discount",
    "shipping_charge",
    "amount_paid",
    "balance_due",
    "supplier_address",
    "customer_address",
    "supplier_phone",
    "supplier_email",
    "tax_id",
}
NUMERIC_FIELDS = {
    "subtotal",
    "tax",
    "total",
    "discount",
    "shipping_charge",
    "amount_paid",
    "balance_due",
}


class Correction(BaseModel):
    field: str = Field(examples=["total"])
    value: object = Field(default=None, examples=[220.00])
    # set (default): correct a known field or add/update a custom dynamic
    # field. remove: delete a dynamic field, or clear a known field to null.
    action: str = Field(default="set", pattern="^(set|remove)$")


@app.patch(
    "/documents/{doc_id}/correct",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Correct/add/remove a field (dynamic schema, re-validates, audit-logged)",
)
def correct(doc_id: str, body: Correction):
    field = body.field.strip()
    reserved = {
        "id",
        "filename",
        "status",
        "result",
        "result_json",
        "fields",
        "extra_fields",
        "line_items",
        "errors",
        "validation_errors",
        "extracted_text",
        "manual_review",
        "error",
        "meta",
        "ai_decision",
    }
    if not field or len(field) > 80 or field.startswith("_") or field in reserved:
        raise _error(400, "INVALID_FIELD", "field name must be 1-80 chars, not reserved")
    value = body.value
    if field in NUMERIC_FIELDS and value is not None and body.action == "set":
        try:
            value = round(float(value), 2)
        except (TypeError, ValueError):
            raise _error(400, "INVALID_VALUE", f"{field} must be a number") from None
    d = db.get_document(doc_id)
    if not d or not d.get("result"):
        raise _error(404, "NOT_FOUND", "no result to correct")
    result = d["result"]
    extra = result.setdefault("extra_fields", {})
    if field in CORRECTABLE:
        old = result.get(field)
        value = None if body.action == "remove" else value
        result[field] = value
        if "_field_meta" in result and field in result["_field_meta"]:
            result["_field_meta"][field] = {
                "value": value,
                "confidence": 1.0 if value is not None else 0.0,
                "source": "manual_correction" if value is not None else None,
            }
    else:  # dynamic custom field, kept under its own (possibly Bangla) name
        old = extra.get(field)
        if body.action == "remove":
            extra.pop(field, None)
            value = None
        else:
            if value is None or str(value).strip() == "":
                raise _error(400, "INVALID_VALUE", "custom field value must not be empty")
            value = str(value)[:500]
            extra[field] = value
    # Dynamic schema view: only fields this document actually has.
    result["fields"] = {
        **{k: result[k] for k in CORRECTABLE if result.get(k) is not None},
        **extra,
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
        doc_id,
        "correction",
        json.dumps(
            {"field": field, "action": body.action, "from": old, "to": value},
            ensure_ascii=False,
        ),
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
    db.update_document(doc_id, status="queued", error=None)
    _executor.submit(run_job, doc_id, d["filename"])
    return {"id": doc_id, "status": "queued"}


def _remove_originals(rows: list[dict]) -> int:
    removed = 0
    for r in rows:
        for path in (
            _stored_path(r["id"], r["filename"]),
            os.path.join(UPLOAD_DIR, r["id"] + "_" + r["filename"]),
        ):
            try:
                os.unlink(path)
                removed += 1
            except OSError:
                pass
    return removed


class DeleteSelected(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=5000)


class ClearAll(BaseModel):
    confirm: bool = False


@app.delete(
    "/documents",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Clear ALL records (documents, history, originals); needs confirm=true",
)
def clear_all(body: ClearAll):
    if not body.confirm:
        raise _error(400, "CONFIRM_REQUIRED", 'send {"confirm": true} to clear all records')
    rows = db.delete_all_documents()
    files = _remove_originals(rows)
    log.warning("clear-all: deleted %d documents, %d original files", len(rows), files)
    return {"deleted": len(rows), "files_removed": files}


@app.post(
    "/documents/delete-selected",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Delete only the selected documents (history + originals)",
)
def delete_selected(body: DeleteSelected):
    ids = list(dict.fromkeys(body.ids))
    rows = db.delete_documents(ids)
    files = _remove_originals(rows)
    return {"deleted": len(rows), "files_removed": files, "ids": [r["id"] for r in rows]}


EXPORT_FIELDS = [
    "invoice_number",
    "invoice_date",
    "due_date",
    "po_number",
    "supplier_name",
    "supplier_address",
    "supplier_phone",
    "supplier_email",
    "tax_id",
    "customer_name",
    "customer_address",
    "subtotal",
    "tax",
    "discount",
    "shipping_charge",
    "total",
    "amount_paid",
    "balance_due",
    "currency",
    "payment_terms",
]


def _export_row(d: dict, dynamic_names: list[str] | None = None) -> dict:
    r = d.get("result") or {}
    row = {
        "document_id": d["id"],
        "filename": d["filename"],
        "status": d["status"],
        "manual_review": d["manual_review"],
        "error": d.get("error"),
    }
    for f in EXPORT_FIELDS:
        row[f] = r.get(f)
    # Dynamic columns: union of fields present across the export, blank
    # where this document does not have that field.
    extra = r.get("extra_fields") or {}
    for name in dynamic_names or []:
        row[name] = extra.get(name, "")
    row["fields"] = json.dumps(r.get("fields") or {}, ensure_ascii=False)
    row["line_items"] = json.dumps(r.get("line_items") or [], ensure_ascii=False)
    row["extra_fields"] = json.dumps(r.get("extra_fields") or {}, ensure_ascii=False)
    row["validation_errors"] = ";".join(e["code"] for e in (d.get("errors") or []))
    ai = d.get("ai_decision") or {}
    row["ai_routing"] = (ai.get("routing") or {}).get("value")
    row["ai_probability"] = (ai.get("routing") or {}).get("probability")
    row["ai_agreement"] = (ai.get("routing") or {}).get("agreement")
    row["ai_document_type"] = (ai.get("document_type") or {}).get("value")
    row["extracted_text"] = d.get("extracted_text") or ""
    return row


MAX_EXPORT_IDS = 5000


def _parse_export_ids(ids: str | None) -> list[str] | None:
    """Selected-export ids: comma-separated, deduped, order preserved.

    None means export-all. Unknown ids are ignored (count reflects what
    was found); an empty or over-cap selection is a clear 400.
    """
    if ids is None:
        return None
    parsed = list(dict.fromkeys(i.strip() for i in ids.split(",") if i.strip()))
    if not parsed:
        raise _error(400, "NO_IDS", "ids must list at least one document id")
    if len(parsed) > MAX_EXPORT_IDS:
        raise _error(400, "TOO_MANY_IDS", f"at most {MAX_EXPORT_IDS} ids per export")
    return parsed


@app.get(
    "/export",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
    summary="Export documents as JSON or CSV, streamed: all, or only ?ids=id1,id2",
)
def export(
    format: str = Query("json", pattern="^(json|csv)$"),
    ids: str | None = Query(None, description="Comma-separated document ids; omit for all"),
):
    selected = _parse_export_ids(ids)
    docs = db.documents_by_ids(selected) if selected is not None else db.iter_documents()
    dynamic_names = db.dynamic_field_names(selected)
    if format == "json":
        rows = [_export_row(d, dynamic_names) for d in docs]
        return {"count": len(rows), "results": rows}

    def stream():
        buf = io.StringIO()
        writer = None
        yield "\ufeff"  # UTF-8 BOM so Excel renders Bangla correctly
        for d in docs:
            row = _export_row(d, dynamic_names)
            if writer is None:
                writer = csv.DictWriter(buf, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(row)
            yield buf.getvalue()
            buf.seek(0)
            buf.truncate(0)
        if writer is None:  # no documents yet: still emit a header row
            yield (
                ",".join(
                    _export_row(
                        {"id": "", "filename": "", "status": "", "manual_review": False},
                        dynamic_names,
                    ).keys()
                )
                + "\r\n"
            )

    return StreamingResponse(
        stream(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": "attachment; filename="
            + ("invoice-results-selected.csv" if selected is not None else "invoice-results.csv")
        },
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

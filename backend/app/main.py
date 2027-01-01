"""AI-Powered Document Intelligence System — FastAPI backend.

Background processing via a persistent DB job queue (jobs survive a
restart; Redis/RQ + PostgreSQL are optional scale-out profiles, see
README/docs_architecture.md). One file may yield several document
records (multi-invoice PDF, register spreadsheet row, TIFF frames).

Security guard layer (see SECURITY.md): NO access key/auth by default —
reviewers clone and run with zero credentials (optional AUTH_ENABLED=1
adds an API key for real deployments). Guards that are always on:
host-header validation, strict security headers/CSP, CORS allow-list,
per-IP rate limit, request-size/method limits, upload quarantine
(zip-bomb/macro/active-PDF/image-bomb), CSV formula escaping, audit log
for destructive actions/exports, structured errors with no internal leaks.
"""

import asyncio
import csv
import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import db, embeddings, llm_local
from .ai_decision import run_ai_decisions
from .articul8_client import get_client as get_articul8_client
from .extraction import extract_invoice
from .processing import (
    PRESET,
    SUPPORTED,
    ProcessingError,
    QuarantineError,
    bangla_ocr_available,
    bangla_ocr_status,
    ocr_available,
    ocr_engine_name,
    performance_info,
    process_document_parts,
)
from .security import RedactingFilter, apply_security_headers, client_ip, csv_safe_row, host_allowed
from .validation import cross_verify, needs_review, validate

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
log = logging.getLogger("docintel.api")
# Scrub any configured external-service secret from log output.
for _handler in logging.getLogger().handlers:
    _handler.addFilter(RedactingFilter([os.getenv("ARTICUL8_API_KEY", "")]))

MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024)
MAX_FILES = int(os.getenv("MAX_FILES_PER_UPLOAD", "2000"))
# SEC-02: hard cap on one upload *batch* (MAX_FILES x MAX_UPLOAD_BYTES
# was a meaningless 400 GB). Split larger ingests into batches or raise.
MAX_BATCH_UPLOAD_BYTES = int(float(os.getenv("MAX_BATCH_UPLOAD_MB", "1024")) * 1024 * 1024)
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "1200"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", os.path.join(os.path.dirname(__file__), "..", "uploads"))
WORKER_CONCURRENCY = max(
    1, int(os.getenv("WORKER_CONCURRENCY", str(min(PRESET["workers"], os.cpu_count() or 2))))
)
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]
ALLOWED_HOSTS = [
    h.strip()
    for h in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,testserver,[::1]").split(",")
    if h.strip()
]
TRUST_PROXY = os.getenv("TRUST_PROXY", "") == "1"
REQUEST_TIMEOUT_SECONDS = float(os.getenv("REQUEST_TIMEOUT_SECONDS", "300"))
MAX_JSON_BYTES = int(os.getenv("MAX_JSON_KB", "1024")) * 1024

AUTH_ENABLED = os.getenv("AUTH_ENABLED", "0") == "1"
AUTH_API_KEY = os.getenv("AUTH_API_KEY", "")


@asynccontextmanager
async def _lifespan(_app):
    start_workers()  # defined below; resolved at startup time
    yield


app = FastAPI(
    lifespan=_lifespan,
    title="Document Intelligence API",
    version="2.2.4",  # synced with CHANGELOG.md (DOC-01)
    description="Upload invoices (PDF/JPG/PNG/TIFF/XLSX/XLS/CSV), extract "
    "structured fields, validate, search and correct. Missing "
    "fields are null, never invented; uncertain records are "
    "flagged MANUAL_REVIEW_REQUIRED.",
    openapi_tags=[
        {"name": "health", "description": "Liveness and readiness"},
        {"name": "documents", "description": "Upload, status, results, correction, export"},
        {
            "name": "search",
            "description": "Keyword and semantic search (embeddings when available, TF-IDF fallback labelled as such)",
        },
    ],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Request-Id", "X-API-Key", "Authorization"],
    expose_headers=["X-Request-Id"],
    max_age=600,
)
db.init_db()

_executor = ThreadPoolExecutor(max_workers=WORKER_CONCURRENCY, thread_name_prefix="docjob")

_hits: dict[str, deque] = defaultdict(deque)


_ALLOWED_METHODS = {"GET", "POST", "PATCH", "DELETE", "HEAD", "OPTIONS"}


def _guard_error(status: int, code: str, message: str, request_id: str) -> JSONResponse:
    resp = JSONResponse(status_code=status, content={"detail": {"code": code, "message": message}})
    resp.headers["X-Request-Id"] = request_id
    return apply_security_headers(resp, "", "http", None)


@app.middleware("http")
async def guard(request: Request, call_next):
    """Security guard: host validation, method/size limits, per-IP rate
    limit, request timeout, strict headers. No auth/key by design."""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    if not host_allowed(request.headers.get("host"), ALLOWED_HOSTS):
        return _guard_error(400, "BAD_HOST", "host header not allowed", request_id)
    if request.method not in _ALLOWED_METHODS:
        return _guard_error(405, "METHOD_NOT_ALLOWED", "method not allowed", request_id)
    if (
        AUTH_ENABLED
        and request.url.path not in ("/health", "/ready")
        and request.method != "OPTIONS"
    ):
        provided = request.headers.get("x-api-key") or (
            request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        )
        # SEC-02: compare as UTF-8 bytes — compare_digest(str, str) raises
        # TypeError on non-ASCII input, turning a bad key into a 500.
        if not AUTH_API_KEY or not hmac.compare_digest(
            provided.encode("utf-8", "surrogatepass"),
            AUTH_API_KEY.encode("utf-8", "surrogatepass"),
        ):
            db.record_audit("auth_failed", client_ip(request, TRUST_PROXY), request.url.path)
            return _guard_error(401, "UNAUTHORIZED", "valid API key required", request_id)
    length = request.headers.get("content-length")
    if length and length.isdigit():
        size = int(length)
        cap = (
            MAX_BATCH_UPLOAD_BYTES + 10 * 1024 * 1024
            if request.url.path == "/documents/upload"
            else MAX_JSON_BYTES
        )
        if size > cap:
            return _guard_error(413, "REQUEST_TOO_LARGE", "request body too large", request_id)
    if request.url.path not in ("/health", "/ready", "/documents/upload") and RATE_LIMIT > 0:
        ip = client_ip(request, TRUST_PROXY)
        now = time.time()
        # SEC-03: evict stale IPs so _hits cannot grow without bound
        # under IP churn (one deque per source IP, kept forever before).
        if len(_hits) > 4096:
            for stale in [k for k, w in _hits.items() if not w or w[-1] < now - 60]:
                del _hits[stale]
        window = _hits[ip]
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= RATE_LIMIT:
            db.record_audit("rate_limited", ip, request.url.path)
            return _guard_error(429, "RATE_LIMITED", "too many requests, retry shortly", request_id)
        window.append(now)
    try:
        if request.url.path in ("/documents/upload", "/export"):
            response = await call_next(request)  # long batch/stream: no timeout cut
        else:
            response = await asyncio.wait_for(call_next(request), REQUEST_TIMEOUT_SECONDS)
    except TimeoutError:
        return _guard_error(504, "REQUEST_TIMEOUT", "request timed out", request_id)
    response.headers["X-Request-Id"] = request_id
    return apply_security_headers(
        response,
        request.url.path,
        request.url.scheme,
        request.headers.get("x-forwarded-proto") if TRUST_PROXY else None,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """422 without echoing submitted input values back."""
    errors = [
        {"field": ".".join(str(x) for x in e.get("loc", [])), "message": e.get("msg", "invalid")}
        for e in exc.errors()
    ]
    resp = JSONResponse(
        status_code=422,
        content={
            "detail": {"code": "VALIDATION_ERROR", "message": "invalid request", "errors": errors}
        },
    )
    return apply_security_headers(resp, request.url.path, request.url.scheme, None)


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    log.exception("unhandled error path=%s", request.url.path)
    resp = JSONResponse(
        status_code=500,
        content={"detail": {"code": "INTERNAL_ERROR", "message": "internal error"}},
    )
    return apply_security_headers(resp, request.url.path, request.url.scheme, None)


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


def sanitise_filename(name: str | None) -> str:
    """Basename only, safe characters; prevents path traversal via filename."""
    base = os.path.basename((name or "document").replace("\\", "/"))
    base = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base).strip(" .") or "document"
    return base[:180]


def _stored_path(doc_id: str, filename: str) -> str:
    return os.path.join(UPLOAD_DIR, doc_id + os.path.splitext(filename)[1].lower())


# --- Cross-verification (BUG-05/BUG-07) --------------------------------------
# One shared validate+cross-verify path for finalise AND manual correction,
# so a correction can never silently drop CROSS_VERIFY_MISMATCH or the
# page/frame flags. Check-and-write runs under one lock so two workers
# finishing a PDF/Excel pair concurrently cannot miss each other, and the
# counterpart document is updated too (bidirectional).
_cross_verify_lock = threading.RLock()
_META_FLAG_CODES = ("FRAMES_TRUNCATED", "POSSIBLE_MULTI_INVOICE", "PAGES_FAILED")


def _norm_invoice_number(value) -> str:
    return str(value).strip().upper() if value is not None else ""


def _file_group(file_type: str | None, filename: str | None = None) -> str:
    ext = (file_type or os.path.splitext(filename or "")[1]).lower()
    if ext == ".pdf":
        return "pdf"
    if ext in (".xlsx", ".xls", ".csv"):
        return "spreadsheet"
    if ext in (".jpg", ".jpeg", ".png", ".tiff", ".tif"):
        return "image"
    return ext.lstrip(".") or "other"


def _pair_type(a_group: str, b_group: str) -> str:
    return "_".join(sorted((a_group, b_group)))


def _meta_flag_errors(meta: dict, prior_errors: list | None = None) -> list[dict]:
    """Page/frame flags from processing meta; on correction, prior flags
    are preserved verbatim when meta no longer carries the raw signal."""
    errors = []
    if meta.get("frames_truncated"):
        errors.append(
            {
                "code": "FRAMES_TRUNCATED",
                "field": None,
                "message": "TIFF frames beyond cap were not OCR'd",
            }
        )
    if meta.get("possible_multi_invoice"):
        errors.append(
            {
                "code": "POSSIBLE_MULTI_INVOICE",
                "field": None,
                "message": "multiple totals but no invoice numbers; check original",
            }
        )
    if meta.get("failed_pages"):
        errors.append(
            {
                "code": "PAGES_FAILED",
                "field": None,
                "message": f"pages {meta['failed_pages']} produced no text; "
                "reprocess to retry failed pages",
            }
        )
    if prior_errors:
        have = {e.get("code") for e in errors}
        errors += [
            e for e in prior_errors if e.get("code") in _META_FLAG_CODES and e["code"] not in have
        ]
    return errors


def _cross_errors_for(doc_id: str, result: dict, group: str, others: list[dict]) -> list[dict]:
    """Cross-verify errors for result against already-stored documents
    with the same invoice number. DUPLICATE_INVOICE is handled by the
    caller (same file type only: a PDF reconciled against its Excel
    register row is the intended pair, not a duplicate); every error
    here carries other_doc_id + pair_type provenance.
    """
    errors: list[dict] = []
    number = _norm_invoice_number(result.get("invoice_number"))
    if not number:
        return errors
    for other in others:
        other_result = other.get("result") or {}
        if _norm_invoice_number(other_result.get("invoice_number")) != number:
            continue
        other_group = _file_group(other.get("file_type"), other.get("filename"))
        pair = _pair_type(group, other_group)
        # Normalise the number spelling on copies so a case/whitespace
        # difference is not reported as INVOICE_NUMBER_MISMATCH.
        a = {**other_result, "invoice_number": result.get("invoice_number")}
        b = {**result}
        for e in cross_verify(a, b):
            if e.get("code") == "INVOICE_NUMBER_MISMATCH":
                continue
            errors.append({**e, "other_doc_id": other["id"], "pair_type": pair})
    return errors


def _validate_and_cross_verify(
    doc_id: str,
    result: dict,
    meta: dict,
    file_type: str | None = None,
    filename: str | None = None,
    prior_errors: list | None = None,
) -> tuple[list[dict], list[dict]]:
    """validate() + cross-verify + meta flags. Returns (errors, others).

    Caller must hold _cross_verify_lock across this + the DB write +
    _sync_counterparts so the pair check-and-write is atomic in-process.
    """
    group = _file_group(file_type, filename)
    ext = (file_type or os.path.splitext(filename or "")[1]).lower()
    others = (
        db.documents_by_invoice(result["invoice_number"], exclude_id=doc_id)
        if result.get("invoice_number")
        else []
    )
    others = [o for o in others if o.get("result")]
    cross_errors = _cross_errors_for(doc_id, result, group, others)
    # DUPLICATE_INVOICE (via validate) only when a same-file-type twin
    # exists; pass this document's exact spelling so validate's exact
    # membership test fires despite case differences in the twin.
    same_type = [o for o in others if (o.get("file_type") or "").lower() == ext and ext]
    existing = {result["invoice_number"]} if same_type and result.get("invoice_number") else set()
    errors = validate(result, existing)
    for e in errors:
        if e.get("code") == "DUPLICATE_INVOICE" and same_type:
            e["other_doc_id"] = same_type[0]["id"]
            e["pair_type"] = _pair_type(group, group)
    errors += cross_errors
    errors += _meta_flag_errors(meta, prior_errors)
    return errors, others


def _sync_counterparts(doc_id: str, result: dict, group: str, ext: str, others: list[dict]) -> None:
    """Bidirectional update (BUG-07): when this document gains/loses a
    cross-verify mismatch (or same-type duplicate) against a counterpart,
    rewrite the counterpart's errors too — the document uploaded first
    must not stay clean when its pair arrives second, and a correction
    that resolves a mismatch must clear both sides."""
    for other in others:
        other_result = other.get("result") or {}
        if not other_result:
            continue
        other_group = _file_group(other.get("file_type"), other.get("filename"))
        pair = _pair_type(group, other_group)
        kept = [
            e
            for e in (other.get("errors") or [])
            if not (
                e.get("other_doc_id") == doc_id
                and e.get("code") in ("CROSS_VERIFY_MISMATCH", "DUPLICATE_INVOICE")
            )
        ]
        fresh = _cross_errors_for(
            other["id"],
            other_result,
            other_group,
            [{"id": doc_id, "result": result, "file_type": ext, "filename": None}],
        )
        # NEW-BUG-01: same file type alone is not a duplicate — stale
        # counterparts (invoice number corrected away) must be cleared,
        # not re-flagged. Only a matching normalised number duplicates.
        number = _norm_invoice_number(result.get("invoice_number"))
        if (
            ext
            and number
            and (other.get("file_type") or "").lower() == ext
            and _norm_invoice_number(other_result.get("invoice_number")) == number
        ):
            fresh.append(
                {
                    "code": "DUPLICATE_INVOICE",
                    "field": "invoice_number",
                    "message": f"invoice {other_result.get('invoice_number')} already processed",
                    "other_doc_id": doc_id,
                    "pair_type": pair,
                }
            )
        new_errors = kept + fresh
        if new_errors == (other.get("errors") or []):
            continue
        ai = other.get("ai_decision") or {}
        manual = needs_review(other_result, new_errors) or bool(
            ai.get("manual_review_raised") and ai.get("status") != "stale_after_correction"
        )
        db.update_document(
            other["id"],
            validation_errors=json.dumps(new_errors),
            manual_review=int(manual),
        )


def _stale_counterparts(doc_id: str, old_number, new_number, others: list[dict]) -> list[dict]:
    """Counterparts under the *previous* invoice number (correction /
    reprocess changed it): they must be re-synced too, or they keep a
    CROSS_VERIFY_MISMATCH pointing at a document that no longer shares
    their number."""
    if not old_number or _norm_invoice_number(old_number) == _norm_invoice_number(new_number):
        return others
    seen = {o["id"] for o in others}
    extra = [
        o
        for o in db.documents_by_invoice(old_number, exclude_id=doc_id)
        if o.get("result") and o["id"] not in seen
    ]
    return others + extra


def _finalise_part(doc_id: str, text: str, meta: dict, digest: str) -> None:
    """Extract -> validate -> cross-verify -> advisory AI -> store one part."""
    result = extract_invoice(text)
    doc = db.get_document(doc_id) or {}
    file_type, filename = doc.get("file_type"), doc.get("filename")
    group = _file_group(file_type, filename)
    ext = (file_type or os.path.splitext(filename or "")[1]).lower()
    with _cross_verify_lock:
        errors, _others = _validate_and_cross_verify(doc_id, result, meta, file_type, filename)
    rule_review = needs_review(result, errors)
    ai_decision = run_ai_decisions(get_articul8_client(), result, errors, meta, text, rule_review)
    # Real embeddings for semantic search when the optional model is
    # present; failure here must never fail the completed document.
    # PERF-03: folded into the single update_document below (no extra
    # history row from a separate set_embedding call).
    embedding_json = None
    try:
        vec = embeddings.embed([text[:4000] + " " + json.dumps(result.get("fields") or {})])
        if vec:
            embedding_json = json.dumps([round(float(x), 6) for x in vec[0]])
    except Exception:
        log.exception("embedding failed doc=%s (document still completes)", doc_id)
    with _cross_verify_lock:
        # Recompute inside the lock: a counterpart may have landed while
        # extraction/AI ran; check-and-write must be one atomic step.
        errors, others = _validate_and_cross_verify(doc_id, result, meta, file_type, filename)
        manual = needs_review(result, errors) or ai_decision["manual_review_raised"]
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
        update = dict(
            status="completed",
            extracted_text=text,
            result_json=json.dumps(result),
            validation_errors=json.dumps(errors),
            manual_review=int(manual),
            processing_meta=json.dumps(meta),
            ai_decision_json=json.dumps(ai_decision),
            content_hash=digest,
            error=None,
        )
        if embedding_json is not None:
            update["embedding_json"] = embedding_json
        db.update_document(doc_id, **update)
        _sync_counterparts(
            doc_id,
            result,
            group,
            ext,
            _stale_counterparts(
                doc_id,
                (doc.get("result") or {}).get("invoice_number"),
                result.get("invoice_number"),
                others,
            ),
        )
    log.info(
        "job completed doc=%s manual_review=%s errors=%d ai_status=%s",
        doc_id,
        manual,
        len(errors),
        ai_decision["status"],
    )


def run_job(doc_id: str, filename: str, data: bytes | None = None) -> None:
    """Background job: process into invoice parts -> finalise each part.

    Extra parts become sibling document records (parent_id = this doc)
    sharing the stored original file. Page progress + per-page cache are
    persisted so large scanned PDFs show progress and resume on retry.
    """
    doc = db.get_document(doc_id)
    if doc is None:
        return  # deleted (clear-all) while queued — never recreate it
    if doc.get("parent_id"):
        # BUG-06: a child part shares the parent's original file;
        # processing the child alone would overwrite it with part 1 and
        # spawn grandchildren. Always (re)process the whole file.
        parent = db.get_document(doc["parent_id"])
        if parent is None:
            db.update_document(doc_id, status="failed", error="ORIGINAL_GONE: parent deleted")
            return
        doc_id, filename, doc = parent["id"], parent["filename"], parent
    db.update_document(doc_id, status="processing")
    try:
        source_id = doc.get("parent_id") or doc_id
        source_path = None
        if data is None:  # batch uploads stream to disk; read one file at a time
            stored = _stored_path(source_id, filename)
            try:
                if filename.lower().endswith(".pdf"):
                    # PERF-02: never load a whole (up to 200MB) PDF into RAM;
                    # hash + magic-sniff from disk, open by path downstream.
                    h = hashlib.sha256()
                    with open(stored, "rb") as fh:
                        data = fh.read(65536)  # head only, for sniffing
                        h.update(data)
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    digest = h.hexdigest()
                    source_path = stored
                else:
                    with open(stored, "rb") as fh:
                        data = fh.read()
                    digest = hashlib.sha256(data).hexdigest()
            except FileNotFoundError:
                db.update_document(
                    doc_id,
                    status="failed",
                    error="ORIGINAL_GONE: original file no longer available",
                )
                return
        else:
            digest = hashlib.sha256(data).hexdigest()

        def progress(partial: dict) -> None:
            current = db.get_document(doc_id)
            meta = {**(current.get("meta") or {}), **partial, "method": "pdf"}
            db.update_document(doc_id, processing_meta=json.dumps(meta))

        parts = process_document_parts(
            filename,
            data,
            progress_cb=progress,
            cached_pages=db.cached_pages(doc_id) or None,
            page_cb=lambda page, text: db.save_page_text(doc_id, page, text),
            source_path=source_path,
        )
        dupes = db.documents_by_hash(digest, exclude_id=doc_id)
        # BUG-06 idempotent reprocess: reuse existing sibling rows (in
        # part order) instead of minting new ones every run; surplus
        # siblings from a previously larger split are deleted after the
        # new parts finalise. Finalise children first, parent last:
        # parent status=completed then means every part is done.
        existing_children = [d for d in db.siblings(doc_id) if d["id"] != doc_id]
        child_ids = {}
        for i in range(1, len(parts)):
            if i - 1 < len(existing_children):
                child_ids[i] = existing_children[i - 1]["id"]
                db.update_document(
                    child_ids[i],
                    filename=filename,
                    size_bytes=doc.get("size_bytes")
                    or (os.path.getsize(source_path) if source_path else len(data)),
                    parent_id=doc_id,
                    part_index=i + 1,
                    part_total=len(parts),
                    status="processing",
                    error=None,
                )
            else:
                child_ids[i] = db.create_document(
                    filename,
                    doc.get("size_bytes")
                    or (os.path.getsize(source_path) if source_path else len(data)),
                    parent_id=doc_id,
                    part_index=i + 1,
                    part_total=len(parts),
                )
        surplus = [d["id"] for d in existing_children[len(parts) - 1 :]]
        db.update_document(doc_id, part_index=1, part_total=len(parts))
        for i in [*range(1, len(parts)), 0]:
            part = parts[i]
            meta = {**part["meta"], "content_sha256": digest}
            if dupes and i == 0:
                meta["duplicate_content_of"] = [d["id"] for d in dupes]
            target = doc_id if i == 0 else child_ids[i]
            if i:
                db.update_document(target, status="processing")
            _finalise_part(target, part["text"], meta, digest)
        if surplus:
            db.delete_documents(surplus)
    except QuarantineError as e:
        db.update_document(doc_id, status="quarantined", error=str(e), manual_review=1)
        db.record_audit("quarantined", None, f"doc={doc_id} {str(e).split(':')[0]}")
        log.warning("job quarantined doc=%s error=%s", doc_id, e)
    except ProcessingError as e:
        db.update_document(doc_id, status="failed", error=str(e))
        log.warning("job failed doc=%s error=%s", doc_id, e)
    except Exception:
        log.exception("job crashed doc=%s", doc_id)
        db.update_document(
            doc_id, status="failed", error="INTERNAL_ERROR: processing failed unexpectedly"
        )


# --- Persistent job queue workers -------------------------------------------
# Jobs are claimed from the DB table, so queued/processing work survives a
# restart (recover_jobs on startup). Redis/RQ is the optional scale-out
# profile; semantics (claim -> run -> finish) are identical.
_worker_stop = threading.Event()


def _worker_loop(name: str) -> None:
    while not _worker_stop.is_set():
        job = None
        try:
            job = db.claim_job(name)
        except Exception:
            log.exception("job claim failed")
        if not job:
            _worker_stop.wait(0.5)
            continue
        doc = db.get_document(job["document_id"])
        if doc is None:
            db.finish_job(job["id"], ok=False, error="document deleted")
            continue
        try:
            run_job(doc["id"], doc["filename"])
            db.finish_job(job["id"], ok=True)
        except Exception as e:  # run_job handles its own errors; belt & braces
            db.finish_job(job["id"], ok=False, error=type(e).__name__)


_workers_started = False


def _workers_enabled() -> bool:
    """NEW-BUG-05: local DB-queue workers run by default, but NOT when
    QUEUE_BACKEND=rq — the RQ worker process owns processing then, and
    API-side DB workers would compete for the fallback queue / waste
    threads. Explicit override: ENABLE_WORKERS=1 forces them on even
    under rq; DISABLE_WORKERS=1 (rq_worker.py) always wins."""
    if os.getenv("DISABLE_WORKERS", "") == "1":
        return False
    if os.getenv("ENABLE_WORKERS", "") == "1":
        return True
    return os.getenv("QUEUE_BACKEND", "db").lower() != "rq"


def start_workers() -> None:
    global _workers_started
    if _workers_started or not _workers_enabled():
        return
    _workers_started = True
    recovered = db.recover_jobs()
    if recovered:
        log.info("job queue: recovered %d job(s) after restart", recovered)
    for i in range(WORKER_CONCURRENCY):
        threading.Thread(
            target=_worker_loop,
            args=(f"worker-{i + 1}",),
            daemon=True,
            name=f"docjob-{i + 1}",
        ).start()


# Start at import too: TestClient without a context manager never fires
# startup, and queued jobs must still run. Daemon threads, DB-claimed.
# _workers_enabled() gates this (and the lifespan call): no local
# workers under QUEUE_BACKEND=rq unless ENABLE_WORKERS=1.
start_workers()


def enqueue(doc_id: str) -> None:
    """Queue a job: persistent DB table by default; Redis/RQ when
    QUEUE_BACKEND=rq (optional scale-out profile), DB fallback on error."""
    if os.getenv("QUEUE_BACKEND", "db").lower() == "rq":
        try:
            from redis import Redis
            from rq import Queue

            conn = Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
            Queue("docintel", connection=conn).enqueue(
                "app.rq_worker.run_job_by_id", doc_id, job_timeout=3600
            )
            return
        except Exception:
            log.exception("RQ enqueue failed; falling back to DB queue")
    db.enqueue_job(doc_id)


@app.get("/health", tags=["health"], summary="Liveness + OCR engine")
def health():
    articul8 = get_articul8_client()
    return {
        "status": "ok",
        "ocr_available": ocr_available(),
        "ocr_engine": ocr_engine_name(),
        "security_guard": "on (no access key by design; see SECURITY.md)",
        # Advisory AI layer state only — the key itself is never exposed.
        "articul8_enabled": articul8.active,
        "articul8_configured": articul8.configured,
        "articul8_circuit": articul8.circuit_state(),
        "llm": llm_local.status(),
        "llm_fallback_enabled": llm_local.enabled(),
        "llm_model": llm_local.model_name() if llm_local.enabled() else None,
        "auth_enabled": AUTH_ENABLED,
        "database": "postgresql" if db.is_postgres() else "sqlite",
        "job_queue": db.job_stats(),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        **embeddings.status(),
        "bangla_ocr_available": bangla_ocr_available(),
        "bangla_ocr": bangla_ocr_status(),
        "worker_concurrency": WORKER_CONCURRENCY,
        **performance_info(),
        "max_files_per_upload": MAX_FILES,
        "max_batch_upload_mb": MAX_BATCH_UPLOAD_BYTES // (1024 * 1024),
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
    summary="Upload one or more documents (background processing)",
)
async def upload(files: list[UploadFile] = File(...)):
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
    created: list[dict] = []
    stored_paths: dict[str, str] = {}
    enqueued: set[str] = set()
    batch_bytes = 0
    try:
        for filename, ext, f in prepared:
            doc_id = db.create_document(filename, 0)
            path = _stored_path(doc_id, filename)
            stored_paths[doc_id] = path
            size, too_big = 0, False
            hasher = hashlib.sha256()
            with open(path, "wb") as fh:
                while chunk := await f.read(1024 * 1024):
                    hasher.update(chunk)
                    size += len(chunk)
                    batch_bytes += len(chunk)
                    if batch_bytes > MAX_BATCH_UPLOAD_BYTES:
                        raise _error(
                            413,
                            "BATCH_TOO_LARGE",
                            f"upload batch exceeds {MAX_BATCH_UPLOAD_BYTES // (1024 * 1024)} MB "
                            "total (MAX_BATCH_UPLOAD_MB); split into smaller batches",
                        )
                    if size > MAX_UPLOAD_BYTES:
                        too_big = True
                        break
                    fh.write(chunk)
            if too_big or size == 0:
                os.unlink(path)
                stored_paths.pop(doc_id, None)
                if len(prepared) == 1:  # single-file upload: hard error like before
                    db.delete_document(doc_id)
                    created.append({"id": doc_id, "filename": filename, "status": "failed"})
                    enqueued.add(doc_id)  # already cleaned up above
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
            db.update_document(doc_id, size_bytes=size, content_hash=hasher.hexdigest())
            created.append({"id": doc_id, "filename": filename, "status": "queued", "_ext": ext})
        # Fast formats first so PDFs/spreadsheets don't wait behind slow OCR.
        for item in sorted(
            created, key=lambda c: c.get("_ext") in (".jpg", ".jpeg", ".png", ".tiff", ".tif")
        ):
            if item["status"] == "queued":
                enqueue(item["id"])
                enqueued.add(item["id"])
    except BaseException:
        # SEC-02 cleanup: client disconnect / batch-cap / disk error must
        # not leave orphan partial files or queued-but-never-enqueued DB
        # rows behind. Anything already enqueued is left to process.
        for item in created:
            if item["id"] in enqueued:
                continue
            path = stored_paths.get(item["id"])
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            db.delete_document(item["id"])
        # The file being written when the failure hit may not be in
        # `created` yet; sweep any stored path not accounted for.
        accounted = {c["id"] for c in created}
        for doc_id, path in stored_paths.items():
            if doc_id not in accounted:
                try:
                    os.unlink(path)
                except OSError:
                    pass
                db.delete_document(doc_id)
        raise
    for item in created:
        item.pop("_ext", None)
    return {"documents": created, "count": len(created)}


@app.get(
    "/documents",
    tags=["documents"],
    summary="List documents (paginated, filterable)",
)
def documents(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, pattern="^(queued|processing|completed|failed|quarantined)$"),
    manual_review: bool | None = None,
):
    return {
        "total": db.count_documents(status, manual_review),
        "limit": limit,
        "offset": offset,
        "documents": db.list_documents(limit, offset, status, manual_review, summary=True),
    }


@app.get(
    "/stats",
    tags=["documents"],
    summary="Aggregate document counts",
)
def stats():
    return db.stats()


@app.get(
    "/documents/{doc_id}/status",
    tags=["documents"],
    summary="Processing status (polling)",
)
def status(doc_id: str):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    meta = d.get("meta") or {}
    return {
        "id": d["id"],
        "status": d["status"],
        "manual_review": d["manual_review"],
        "error": d["error"],
        "part_index": d.get("part_index"),
        "part_total": d.get("part_total"),
        "parent_id": d.get("parent_id"),
        "progress": {
            "pages_done": meta.get("pages_done"),
            "pages_total": meta.get("pages_total"),
            "failed_pages": meta.get("failed_pages") or [],
        },
    }


@app.get(
    "/documents/{doc_id}",
    tags=["documents"],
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
    summary="Serve the original uploaded file (inline preview/download)",
)
def original(doc_id: str):
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    # Path is built from the server-generated id + sanitised extension only;
    # no user-controlled path segment reaches the filesystem.
    source_id = d.get("parent_id") or doc_id  # parts share the source file
    path = _stored_path(source_id, d["filename"])
    if not os.path.exists(path):
        legacy = os.path.join(UPLOAD_DIR, source_id + "_" + d["filename"])
        path = legacy if os.path.exists(legacy) else path
    if not os.path.exists(path):
        raise _error(410, "ORIGINAL_GONE", "original file no longer available")
    ext = os.path.splitext(d["filename"])[1].lower()
    # Only PDF/images preview inline (under CSP sandbox); spreadsheets/CSV
    # download as attachments so a browser never renders them as active
    # content from this origin.
    disposition = (
        "inline" if ext in (".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif") else "attachment"
    )
    return FileResponse(
        path,
        media_type=_MEDIA_TYPES.get(ext, "application/octet-stream"),
        filename=d["filename"],
        content_disposition_type=disposition,
    )


@app.get(
    "/documents/{doc_id}/history",
    tags=["documents"],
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
    if body.action == "set" and isinstance(value, bool):
        # BUG-02: bool is an int subclass — True must not become 1.00.
        raise _error(400, "INVALID_VALUE", f"{field} must not be a boolean")
    if field in NUMERIC_FIELDS and value is not None and body.action == "set":
        # BUG-02: reject NaN/Infinity (they slipped past v<0 checks and
        # produced non-standard JSON) and round with Decimal
        # ROUND_HALF_UP instead of binary-float round() (2.675 -> 2.68).
        try:
            dec = Decimal(str(value).strip())
        except (InvalidOperation, ValueError, AttributeError):
            raise _error(400, "INVALID_VALUE", f"{field} must be a number") from None
        if not dec.is_finite():
            raise _error(400, "INVALID_VALUE", f"{field} must be a finite number")
        value = float(dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    elif body.action == "set" and isinstance(value, float) and not math.isfinite(value):
        raise _error(400, "INVALID_VALUE", f"{field} must be a finite number")
    d = db.get_document(doc_id)
    if not d or not d.get("result"):
        raise _error(404, "NOT_FOUND", "no result to correct")
    result = d["result"]
    old_invoice_number = result.get("invoice_number")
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
    # BUG-05/07: re-run the SAME validate+cross-verify+meta-flag path as
    # finalise (preserving CROSS_VERIFY_MISMATCH and page/frame flags),
    # update counterparts bidirectionally, all under the cross-verify
    # lock so check-and-write cannot race a concurrent finalise.
    with _cross_verify_lock:
        errors, others = _validate_and_cross_verify(
            doc_id,
            result,
            d.get("meta") or {},
            d.get("file_type"),
            d.get("filename"),
            prior_errors=d.get("errors") or [],
        )
        # The advisory AI decision described the pre-correction values;
        # mark it stale rather than presenting it as current.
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
        _sync_counterparts(
            doc_id,
            result,
            _file_group(d.get("file_type"), d.get("filename")),
            (d.get("file_type") or "").lower(),
            _stale_counterparts(doc_id, old_invoice_number, result.get("invoice_number"), others),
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
    summary="Reprocess a document from its stored original file",
)
def reprocess(doc_id: str, fresh: bool = Query(False)):
    """Reprocess from the stored original. Child parts redirect to their
    parent (the whole file is re-split idempotently, BUG-06);
    ?fresh=true drops the per-page OCR cache first so pages are
    re-OCR'd instead of resumed from cache."""
    d = db.get_document(doc_id)
    if not d:
        raise _error(404, "NOT_FOUND", "document not found")
    target_id = d.get("parent_id") or doc_id
    target = db.get_document(target_id) if target_id != doc_id else d
    if target is None:
        raise _error(410, "ORIGINAL_GONE", "original file no longer available")
    path = _stored_path(target_id, target["filename"])
    if not os.path.exists(path):  # legacy MVP naming fallback
        legacy = os.path.join(UPLOAD_DIR, target_id + "_" + target["filename"])
        path = legacy if os.path.exists(legacy) else path
    if not os.path.exists(path):
        raise _error(410, "ORIGINAL_GONE", "original file no longer available")
    if fresh:
        db.clear_page_cache(target_id)
    db.update_document(target_id, status="queued", error=None)
    for sibling in db.siblings(target_id):
        if sibling["id"] != target_id:
            db.update_document(sibling["id"], status="queued", error=None)
    enqueue(target_id)
    out = {"id": target_id, "status": "queued", "fresh": bool(fresh)}
    if target_id != doc_id:
        out["redirected_from"] = doc_id
    return out


def _remove_originals(rows: list[dict]) -> int:
    removed = 0
    deleting = {r["id"] for r in rows}
    for r in rows:
        if r.get("parent_id"):
            continue  # part record: original belongs to the parent record
        remaining = [d for d in db.siblings(r["id"]) if d["id"] not in deleting]
        if remaining:
            continue  # other parts still need the shared original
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
    summary="Clear ALL records (documents, history, originals); needs confirm=true",
)
def clear_all(body: ClearAll, request: Request):
    if not body.confirm:
        raise _error(400, "CONFIRM_REQUIRED", 'send {"confirm": true} to clear all records')
    rows = db.delete_all_documents()
    files = _remove_originals(rows)
    db.record_audit(
        "clear_all", client_ip(request, TRUST_PROXY), f"deleted={len(rows)} files={files}"
    )
    log.warning("clear-all: deleted %d documents, %d original files", len(rows), files)
    return {"deleted": len(rows), "files_removed": files}


@app.post(
    "/documents/delete-selected",
    tags=["documents"],
    summary="Delete only the selected documents (history + originals)",
)
def delete_selected(body: DeleteSelected, request: Request):
    ids = list(dict.fromkeys(body.ids))
    rows = db.delete_documents(ids)
    files = _remove_originals(rows)
    db.record_audit(
        "delete_selected", client_ip(request, TRUST_PROXY), f"deleted={len(rows)} files={files}"
    )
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

# Export column order: the invoice columns a human scans first, then the
# remaining invoice fields, dynamic fields, document metadata, and the
# wide free-text columns last (extracted_text very last) so a spreadsheet
# opens on the useful data instead of ids and a wall of OCR text.
EXPORT_CORE_COLUMNS = [
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "customer_name",
    "subtotal",
    "tax",
    "total",
    "currency",
    "item_names",
]
EXPORT_META_COLUMNS = [
    "filename",
    "status",
    "manual_review",
    "error",
    "part_index",
    "part_total",
    "parent_document_id",
    "document_id",
    "ai_routing",
    "ai_probability",
    "ai_agreement",
    "ai_document_type",
]
EXPORT_WIDE_COLUMNS = [
    "validation_errors",
    "fields",
    "line_items",
    "extra_fields",
    "extracted_text",
]
EXPORT_MONEY_COLUMNS = {
    "subtotal",
    "tax",
    "discount",
    "shipping_charge",
    "total",
    "amount_paid",
    "balance_due",
}
EXPORT_DATE_COLUMNS = {"invoice_date", "due_date"}


def _export_columns(dynamic_names: list[str] | None = None) -> list[str]:
    rest = [f for f in EXPORT_FIELDS if f not in EXPORT_CORE_COLUMNS]
    return (
        EXPORT_CORE_COLUMNS
        + rest
        + list(dynamic_names or [])
        + EXPORT_META_COLUMNS
        + EXPORT_WIDE_COLUMNS
    )


def _export_row(d: dict, dynamic_names: list[str] | None = None) -> dict:
    r = d.get("result") or {}
    row = {
        "document_id": d["id"],
        "filename": d["filename"],
        "part_index": d.get("part_index") or 1,
        "part_total": d.get("part_total") or 1,
        "parent_document_id": d.get("parent_id") or "",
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
    row["item_names"] = "; ".join(
        str(i.get("description")) for i in (r.get("line_items") or []) if i.get("description")
    )
    row["line_items"] = json.dumps(r.get("line_items") or [], ensure_ascii=False)
    row["extra_fields"] = json.dumps(r.get("extra_fields") or {}, ensure_ascii=False)
    row["validation_errors"] = ";".join(e["code"] for e in (d.get("errors") or []))
    ai = d.get("ai_decision") or {}
    row["ai_routing"] = (ai.get("routing") or {}).get("value")
    row["ai_probability"] = (ai.get("routing") or {}).get("probability")
    row["ai_agreement"] = (ai.get("routing") or {}).get("agreement")
    row["ai_document_type"] = (ai.get("document_type") or {}).get("value")
    row["extracted_text"] = d.get("extracted_text") or ""
    return {col: row.get(col) for col in _export_columns(dynamic_names)}


def _csv_row(row: dict) -> dict:
    """CSV-only view: flatten extracted_text newlines to " | " so Excel
    does not blow the row height up to fit the whole OCR text. JSON and
    XLSX keep the full multiline value."""
    out = dict(row)
    text = out.get("extracted_text") or ""
    out["extracted_text"] = " | ".join(
        part.strip() for part in re.split(r"\r\n|\r|\n", str(text)) if part.strip()
    )
    return out


_XLSX_WIDTHS = {
    "invoice_number": 18,
    "invoice_date": 13,
    "due_date": 13,
    "po_number": 14,
    "supplier_name": 26,
    "customer_name": 26,
    "supplier_address": 30,
    "customer_address": 30,
    "supplier_phone": 16,
    "supplier_email": 24,
    "tax_id": 16,
    "subtotal": 14,
    "tax": 12,
    "discount": 12,
    "shipping_charge": 14,
    "total": 14,
    "amount_paid": 14,
    "balance_due": 14,
    "currency": 10,
    "payment_terms": 16,
    "item_names": 36,
    "filename": 30,
    "status": 13,
    "manual_review": 14,
    "error": 30,
    "part_index": 10,
    "part_total": 10,
    "parent_document_id": 20,
    "document_id": 20,
    "ai_routing": 16,
    "ai_probability": 13,
    "ai_agreement": 13,
    "ai_document_type": 16,
    "validation_errors": 34,
    "fields": 50,
    "line_items": 50,
    "extra_fields": 40,
    "extracted_text": 70,
}
_XLSX_STATUS_FILLS = {
    "completed": "D9EAD3",
    "failed": "F4CCCC",
    "quarantined": "FCE5CD",
    "processing": "FFF2CC",
    "queued": "D9E2F3",
}


def _xlsx_bytes(rows: list[dict], columns: list[str]) -> bytes:
    """Formatted Excel export: styled/frozen/filterable header, sensible
    widths, fixed row height, real numbers/dates, review highlighting.
    Wide text columns keep the full value with wrap OFF so the sheet
    stays scannable (full text visible in the formula bar)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "Invoices"
    header_fill = PatternFill("solid", fgColor="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    review_fill = PatternFill("solid", fgColor="FCE5CD")
    no_wrap = Alignment(wrap_text=False, vertical="center")
    ws.append([col.replace("_", " ").title() for col in columns])
    ws.row_dimensions[1].height = 22
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(wrap_text=False, vertical="center", horizontal="center")
    for idx, col in enumerate(columns, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = _XLSX_WIDTHS.get(col, 20)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(rows) + 1}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    for row in rows:
        values = []
        for col in columns:
            value = row.get(col)
            if col in EXPORT_DATE_COLUMNS and isinstance(value, str) and value:
                try:
                    value = date.fromisoformat(value[:10])
                except ValueError:
                    pass
            elif isinstance(value, str):
                value = csv_safe_row({col: value})[col]
            values.append(value)
        ws.append(values)
        cells = ws[ws.max_row]
        ws.row_dimensions[ws.max_row].height = 18
        review = bool(row.get("manual_review"))
        for col, cell in zip(columns, cells, strict=True):
            cell.alignment = no_wrap
            if col in EXPORT_MONEY_COLUMNS and isinstance(cell.value, (int, float)):
                cell.number_format = "#,##0.00"
            elif col in EXPORT_DATE_COLUMNS and isinstance(cell.value, date):
                cell.number_format = "yyyy-mm-dd"
            elif col == "ai_probability" and isinstance(cell.value, (int, float)):
                cell.number_format = "0.000"
            if col == "status" and str(cell.value) in _XLSX_STATUS_FILLS:
                cell.fill = PatternFill("solid", fgColor=_XLSX_STATUS_FILLS[str(cell.value)])
            elif col == "manual_review" and review:
                cell.fill = review_fill
                cell.font = Font(bold=True, color="7F6000")
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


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
    summary="Export documents as XLSX, JSON or CSV: all, or only ?ids=id1,id2",
)
def export(
    request: Request,
    format: str = Query("json", pattern="^(json|csv|xlsx)$"),
    ids: str | None = Query(None, description="Comma-separated document ids; omit for all"),
):
    selected = _parse_export_ids(ids)
    db.record_audit(
        "export",
        client_ip(request, TRUST_PROXY),
        f"format={format} selected={len(selected) if selected is not None else 'all'}",
    )
    docs = db.documents_by_ids(selected) if selected is not None else db.iter_documents()
    dynamic_names = db.dynamic_field_names(selected)
    if format == "json":
        rows = [_export_row(d, dynamic_names) for d in docs]
        return {"count": len(rows), "results": rows}
    if format == "xlsx":
        rows = [_export_row(d, dynamic_names) for d in docs]
        return Response(
            content=_xlsx_bytes(rows, _export_columns(dynamic_names)),
            media_type=("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            headers={
                "Content-Disposition": "attachment; filename="
                + (
                    "invoice-results-selected.xlsx"
                    if selected is not None
                    else "invoice-results.xlsx"
                )
            },
        )

    def stream():
        buf = io.StringIO()
        writer = None
        yield "\ufeff"  # UTF-8 BOM so Excel renders Bangla correctly
        for d in docs:
            row = _export_row(d, dynamic_names)
            if writer is None:
                writer = csv.DictWriter(buf, fieldnames=list(row.keys()))
                writer.writeheader()
            writer.writerow(csv_safe_row(_csv_row(row)))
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
    summary="Keyword/semantic search with structured filters "
    "(date_from/to, min/max_total, supplier, currency, invoice_number)",
)
def search(
    q: str = Query("", max_length=200),
    mode: str = Query("keyword", pattern="^(keyword|semantic)$"),
    date_from: str | None = Query(None, description="invoice_date >= YYYY-MM-DD"),
    date_to: str | None = Query(None, description="invoice_date <= YYYY-MM-DD"),
    min_total: float | None = Query(None),
    max_total: float | None = Query(None),
    supplier: str | None = Query(None, max_length=200),
    currency: str | None = Query(None, max_length=10),
    invoice_number: str | None = Query(None, max_length=100),
    limit: int = Query(500, ge=1, le=5000),
):
    # GAP-02 structured filters. q is optional when filters are given.
    for name, value in (("date_from", date_from), ("date_to", date_to)):
        if value:
            try:
                date.fromisoformat(value)
            except ValueError:
                raise _error(400, "INVALID_FILTER", f"{name} must be YYYY-MM-DD") from None
    if date_from and date_to and date_from > date_to:
        raise _error(400, "INVALID_FILTER", "date_from must not be after date_to")
    for name, value in (("min_total", min_total), ("max_total", max_total)):
        if value is not None and not math.isfinite(value):
            raise _error(400, "INVALID_FILTER", f"{name} must be a finite number")
    if min_total is not None and max_total is not None and min_total > max_total:
        raise _error(400, "INVALID_FILTER", "min_total must not exceed max_total")
    filters = {
        "date_from": date_from,
        "date_to": date_to,
        "min_total": min_total,
        "max_total": max_total,
        "supplier": supplier,
        "currency": currency.upper() if currency else None,
        "invoice_number": invoice_number,
    }

    def structured_ok(d: dict) -> bool:
        r = d.get("result") or {}
        if date_from or date_to:
            inv_date = str(r.get("invoice_date") or "")[:10]
            if not inv_date:
                return False
            if date_from and inv_date < date_from:
                return False
            if date_to and inv_date > date_to:
                return False
        if min_total is not None or max_total is not None:
            total = r.get("total")
            if isinstance(total, bool) or not isinstance(total, (int, float)):
                return False
            if not math.isfinite(total):
                return False
            if min_total is not None and total < min_total:
                return False
            if max_total is not None and total > max_total:
                return False
        if supplier and supplier.casefold() not in str(r.get("supplier_name") or "").casefold():
            return False
        if currency and str(r.get("currency") or "").upper() != currency.upper():
            return False
        if invoice_number and _norm_invoice_number(r.get("invoice_number")) != _norm_invoice_number(
            invoice_number
        ):
            return False
        return True

    # SQL prefilter (status + invoice column + LIKE) then exact checks.
    candidates = db.search_candidates(
        q=q if mode == "keyword" else "",
        invoice_number=invoice_number,
        supplier=supplier,
        currency=currency,
    )
    docs = [d for d in candidates if structured_ok(d)]
    if mode == "semantic" and docs:
        query_vec = embeddings.embed([q]) if q else []
        stored = db.embeddings() if query_vec else {}
        if query_vec:
            # GAP-02 missing-embedding fallback: backfill embeddings for
            # documents processed before embeddings existed (or while the
            # model was unavailable) instead of silently dropping them
            # from semantic results.
            missing = [d for d in docs if d["id"] not in stored]
            if missing:
                try:
                    vecs = embeddings.embed(
                        [
                            (d.get("extracted_text") or "")[:4000]
                            + " "
                            + json.dumps((d.get("result") or {}).get("fields") or {})
                            for d in missing
                        ]
                    )
                except Exception:
                    vecs = []
                    log.exception("embedding backfill failed; TF-IDF fallback for missing docs")
                for d, vec in zip(missing, vecs or [], strict=False):
                    if vec:
                        stored[d["id"]] = vec
                        try:
                            db.set_embedding(d["id"], vec)
                        except Exception:
                            log.exception("embedding backfill store failed doc=%s", d["id"])
            ranked = sorted(
                (
                    (d, embeddings.cosine(query_vec[0], stored[d["id"]]))
                    for d in docs
                    if d["id"] in stored
                ),
                key=lambda x: -x[1],
            )
            results = [{"document": d, "score": round(float(sc), 4)} for d, sc in ranked if sc > 0]
            still_missing = [d for d in docs if d["id"] not in stored]
            note = None
            if still_missing:
                # Last-resort lexical fallback for docs with no embedding
                # even after backfill, so they remain findable; labelled.
                note = (
                    f"{len(still_missing)} document(s) had no embedding; "
                    "matched by keyword fallback"
                )
                if q:
                    ql = q.lower()
                    results += [
                        {"document": d, "score": None}
                        for d in still_missing
                        if ql in (d.get("extracted_text") or "").lower()
                        or ql in json.dumps(d.get("result") or {}).lower()
                    ]
            out = {
                "mode": "semantic_embeddings",
                "embedding_model": embeddings.model_name(),
                "filters": filters,
                "count": len(results[:limit]),
                "results": results[:limit],
            }
            if note:
                out["note"] = note
            return out
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        corpus = [
            (d.get("extracted_text") or "") + " " + json.dumps(d.get("result") or {}) for d in docs
        ]
        try:
            matrix = TfidfVectorizer(stop_words="english").fit_transform(corpus + [q])
            sims = cosine_similarity(matrix[-1], matrix[:-1])[0]
            ranked = sorted(zip(docs, sims, strict=True), key=lambda x: -x[1])
            results = [{"document": d, "score": round(float(sc), 4)} for d, sc in ranked if sc > 0]
            return {
                "mode": "semantic_tfidf",
                "note": "TF-IDF lexical fallback; install fastembed for real embeddings",
                "filters": filters,
                "count": len(results[:limit]),
                "results": results[:limit],
            }
        except ValueError:
            pass  # empty vocabulary -> keyword fallback
    ql = q.lower()
    hits = [
        d
        for d in docs
        if not ql
        or ql in (d.get("extracted_text") or "").lower()
        or ql in json.dumps(d.get("result") or {}).lower()
    ]
    return {
        "mode": "keyword",
        "filters": filters,
        "count": len(hits[:limit]),
        "results": [{"document": d, "score": None} for d in hits[:limit]],
    }

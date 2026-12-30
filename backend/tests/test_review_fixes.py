"""External-review fixes: multi-invoice split, register rows, multi-page
TIFF, LLM auto-detect, parallel scanned PDF + progress/resume, persistent
queue, embeddings search, optional auth, PostgreSQL placeholder layer."""

import io
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pymupdf
from app import db, embeddings, llm_local
from app.extraction import extract_invoice
from app.main import app
from app.processing import ocr_available, process_document_parts, split_text_into_invoices
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

client = TestClient(app)


def inv(n, total=None):
    total = total or 100 * n
    return (
        f"Invoice\nInvoice Number: INV-{n}\nDate: 2026-01-0{n}\n"
        f"Supplier: Seller {n} Ltd\nCustomer: Buyer {n}\n"
        f"Subtotal: {total - 10:.2f}\nTax: 10.00\nTotal: {total:.2f}\nCurrency: USD"
    )


def make_pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    return doc.tobytes()


def upload_and_wait(filename, data, mime="application/octet-stream", timeout=60):
    r = client.post("/documents/upload", files=[("files", (filename, data, mime))])
    assert r.status_code == 202, r.text
    doc_id = r.json()["documents"][0]["id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed", "quarantined"):
            return d
        time.sleep(0.3)
    raise AssertionError("processing timed out")


# FIX 1 ---------------------------------------------------------------------
def test_three_invoice_pdf_splits_into_three_records():
    d = upload_and_wait("multi.pdf", make_pdf([inv(1), inv(2), inv(3)]), "application/pdf")
    assert d["status"] == "completed" and d["part_total"] == 3
    parts = db.siblings(d["id"])
    assert [p["result"]["invoice_number"] for p in parts] == ["INV-1", "INV-2", "INV-3"]
    assert [p["result"]["total"] for p in parts] == [100.0, 200.0, 300.0]
    assert all(p["filename"] == "multi.pdf" for p in parts)
    # searchable + exportable per part
    hits = client.get("/search", params={"q": "Seller 2"}).json()["results"]
    assert any(h["document"]["result"]["invoice_number"] == "INV-2" for h in hits)
    rows = client.get("/export", params={"format": "json"}).json()["results"]
    assert {r["invoice_number"] for r in rows} >= {"INV-1", "INV-2", "INV-3"}


def test_single_invoice_multipage_does_not_split():
    page2 = "Invoice Number: INV-1 (continued)\nItem B | 1 | 40.00 | 40.00\nTotal: 100.00"
    parts = process_document_parts("one.pdf", make_pdf([inv(1), page2]))
    assert len(parts) == 1
    # continuation page without any invoice number also stays
    parts = process_document_parts("one.pdf", make_pdf([inv(1), "Notes: thank you"]))
    assert len(parts) == 1


def test_two_invoices_one_page_split():
    chunks = split_text_into_invoices(inv(1) + "\n\n" + inv(2))
    assert len(chunks) == 2
    assert extract_invoice(chunks[1])["invoice_number"] == "INV-2"


# FIX 2 ---------------------------------------------------------------------
REGISTER = (
    b"Invoice Number,Date,Supplier,Customer,Subtotal,Tax,Total,Currency\n"
    b"INV-1,2026-01-01,Alpha Ltd,Beta,90,10,100,USD\n"
    b"INV-2,2026-01-02,Gamma Ltd,Delta,180,20,200,USD\n"
    b"INV-3,2026-01-03,Epsilon Ltd,Zeta,,5,55,USD\n"
)


def test_csv_register_one_record_per_row_header_never_data():
    d = upload_and_wait("register.csv", REGISTER, "text/csv")
    parts = db.siblings(d["id"])
    assert len(parts) == 3
    assert [p["result"]["invoice_number"] for p in parts] == ["INV-1", "INV-2", "INV-3"]
    assert [p["result"]["total"] for p in parts] == [100.0, 200.0, 55.0]
    assert parts[2]["result"]["subtotal"] is None  # empty cell stays null
    assert all(p["result"]["invoice_number"] != "Date" for p in parts)


def test_xlsx_register_and_bangla_headers():
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["ইনভয়েস নম্বর", "তারিখ", "সরবরাহকারী", "ক্রেতা", "উপমোট", "ভ্যাট", "সর্বমোট", "মুদ্রা"])
    ws.append(["INV-BN-1", "2026-01-01", "ঢাকা ট্রেডার্স", "ক্রেতা এক", 90, 10, 100, "BDT"])
    ws.append(["INV-BN-2", "2026-01-02", "চট্টগ্রাম ট্রেডার্স", "ক্রেতা দুই", 180, 20, 200, "BDT"])
    buf = io.BytesIO()
    wb.save(buf)
    parts = process_document_parts("register.xlsx", buf.getvalue())
    assert len(parts) == 2
    r = extract_invoice(parts[0]["text"])
    assert r["invoice_number"] == "INV-BN-1" and r["total"] == 100.0


def test_single_invoice_sheet_still_works():
    parts = process_document_parts(
        "one.csv", b"Invoice Number,INV-88\nSupplier,Acme Ltd\nTotal,42.00\nCurrency,USD\n"
    )
    assert len(parts) == 1
    assert extract_invoice(parts[0]["text"])["invoice_number"] == "INV-88"


def test_register_cross_checks_against_pdf():
    # Same invoice number in register row and PDF with different total.
    upload_and_wait("reg2.csv", REGISTER.replace(b"INV-1", b"INV-X1"), "text/csv")
    d = upload_and_wait(
        "invx1.pdf", make_pdf([inv(9).replace("INV-9", "INV-X1")]), "application/pdf"
    )
    codes = [e["code"] for e in d["errors"]]
    assert any("CROSS_VERIFY" in c for c in codes), codes


# FIX 3 ---------------------------------------------------------------------
def test_multipage_tiff_ocrs_all_frames():
    if not ocr_available():
        return
    imgs = []
    for n in (1, 2):
        im = Image.new("RGB", (900, 450), "white")
        ImageDraw.Draw(im).text((30, 30), inv(n), fill="black")
        imgs.append(im)
    buf = io.BytesIO()
    imgs[0].save(buf, format="TIFF", save_all=True, append_images=imgs[1:])
    parts = process_document_parts("multi.tiff", buf.getvalue())
    assert len(parts) == 2  # both frames OCR'd, then split per invoice
    assert extract_invoice(parts[1]["text"])["invoice_number"] == "INV-2"
    assert parts[0]["meta"]["frames"] == 2
    assert parts[0]["meta"]["failed_pages"] == []


# FIX 4 ---------------------------------------------------------------------
def test_llm_auto_detect_status_honest(monkeypatch):
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.delenv("LLM_FALLBACK", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")  # nothing listening
    llm_local._status_cache.update(at=0.0, value=None)
    st = llm_local.status(force=True)
    assert st["mode"] == "auto" and st["active"] is False
    assert st["reason"] == "ollama_not_reachable"
    health = client.get("/health").json()
    assert health["llm"]["reason"] == "ollama_not_reachable"
    llm_local._status_cache.update(at=0.0, value=None)


def test_llm_off_never_calls(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "off")
    assert llm_local.enabled() is False
    r = extract_invoice("Alpha billed Beta. Reference INV-7. Total payable 100 USD.")
    assert r["_llm"]["status"] == "unavailable:off"


# FIX 5 ---------------------------------------------------------------------
def test_scanned_pdf_progress_and_page_cache_resume():
    if not ocr_available():
        return
    doc = pymupdf.open()
    for n in (1, 2, 3):
        im = Image.new("RGB", (900, 450), "white")
        ImageDraw.Draw(im).text((30, 30), inv(n), fill="black")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        page = doc.new_page(width=900, height=450)
        page.insert_image(page.rect, stream=buf.getvalue())
    d = upload_and_wait("scanned3.pdf", doc.tobytes(), "application/pdf", timeout=120)
    assert d["status"] == "completed"
    status = client.get(f"/documents/{d['id']}/status").json()
    assert status["progress"]["pages_total"] == 3
    assert status["progress"]["pages_done"] == 3
    assert status["progress"]["failed_pages"] == []
    assert len(db.cached_pages(d["id"])) == 3  # resume cache persisted
    assert d["part_total"] == 3


def test_upload_limit_default_200mb():
    health = client.get("/health").json()
    assert health["max_upload_mb"] == 200


# Upgrades ------------------------------------------------------------------
def test_persistent_queue_recovery():
    # Hold the DB lock so background workers cannot claim our job first
    # (RLock: this thread's own db calls still proceed).
    with db._lock:
        _queue_recovery_body()


def _queue_recovery_body():
    doc_id = db.create_document("queued.pdf", 10)
    job_id = db.enqueue_job(doc_id)
    job = db.claim_job("test-worker", document_id=doc_id)
    assert job and job["id"] == job_id and job["status"] == "processing"
    recovered = db.recover_jobs()  # simulate restart mid-job
    assert recovered >= 1
    job2 = db.claim_job("test-worker-2", document_id=doc_id)
    assert job2 and job2["document_id"] == doc_id
    db.finish_job(job2["id"], ok=True)
    db.delete_document(doc_id)


def test_embeddings_search_with_fake_embedder():
    def fake(texts):
        return [[1.0, 0.0] if "zebra" in t.lower() else [0.0, 1.0] for t in texts]

    embeddings.set_embedder(fake)
    try:
        d = upload_and_wait(
            "zebra.csv",
            b"Invoice Number,INV-Z1\nSupplier,Zebra Supplies Ltd\nTotal,10.00\nCurrency,USD\n",
            "text/csv",
        )
        assert d["has_embedding"] is True
        res = client.get("/search", params={"q": "zebra", "mode": "semantic"}).json()
        assert res["mode"] == "semantic_embeddings"
        assert res["results"][0]["document"]["id"] == d["id"]
    finally:
        embeddings.set_embedder(None)


def test_semantic_fallback_labelled_tfidf():
    embeddings.set_embedder(None)
    res = client.get("/search", params={"q": "invoice", "mode": "semantic"}).json()
    assert res["mode"] in ("semantic_tfidf", "semantic_embeddings")
    if res["mode"] == "semantic_tfidf":
        assert "TF-IDF" in res["note"]


def test_postgres_placeholder_translation():
    class FakeCursor:
        pass

    # _PgConn translates ? -> %s without needing a live server: check source
    # behaviour via a stubbed psycopg module.
    import types

    calls = []
    fake = types.ModuleType("psycopg")
    fake.rows = types.SimpleNamespace(dict_row=object())

    class FakeConn:
        def execute(self, sql, params=()):
            calls.append((sql, params))
            return FakeCursor()

        def cursor(self):
            return self

        def executemany(self, sql, seq):
            calls.append((sql, seq))

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    fake.connect = lambda url, row_factory=None: FakeConn()
    rows_mod = types.ModuleType("psycopg.rows")
    rows_mod.dict_row = object()
    fake.rows = rows_mod
    sys.modules["psycopg"] = fake
    sys.modules["psycopg.rows"] = rows_mod
    try:
        conn = db._PgConn("postgresql://x")
        conn.execute("SELECT * FROM documents WHERE id=?", ("a",))
        assert calls[0][0].endswith("id=%s")
    finally:
        sys.modules.pop("psycopg", None)
        sys.modules.pop("psycopg.rows", None)

"""Audit C fixes: NEW-BUG-01/02/04/05 (backend part), SEC-03 (.xls).

Covers false DUPLICATE_INVOICE on stale same-type counterparts,
post-%%EOF active-content scan on PDFs > 64 KB (head-only data),
4-place unit_price/quantity vs 2-place totals, local workers staying
off under QUEUE_BACKEND=rq, and .xls macro markers narrowed to real
OLE macro-storage names (benign "VBA" cell text passes).
"""

import io
import os
import random
import sys
import tempfile
import time
import uuid

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pymupdf
import pytest
from app import db
from app import main as main_mod
from app.extraction import _num, extract_invoice, extract_line_items
from app.main import app
from app.processing import QuarantineError, _guard_xls, _ole_storage_entry, security_scan
from app.validation import validate
from fastapi.testclient import TestClient
from PIL import Image

client = TestClient(app)
SFX = uuid.uuid4().hex[:6].upper()


def inv_text(number, total=100):
    return (
        f"Invoice\nInvoice Number: {number}\nDate: 2026-01-01\n"
        f"Supplier: Seller Ltd\nCustomer: Buyer Ltd\n"
        f"Subtotal: {total - 10:.2f}\nTax: 10.00\nTotal: {total:.2f}\nCurrency: USD"
    )


def make_pdf(text):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    return doc.tobytes()


def make_big_pdf(text):
    """Valid PDF > 64 KB (noise image), so %%EOF is beyond the head."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    rng = random.Random(42)
    img = Image.frombytes("RGB", (200, 200), rng.randbytes(200 * 200 * 3))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page.insert_image(pymupdf.Rect(72, 200, 400, 500), stream=buf.getvalue())
    data = doc.tobytes()
    assert len(data) > 65536
    assert b"%%EOF" not in data[:65536]  # head-only scan would miss the tail
    return data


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


# NEW-BUG-01 -------------------------------------------------------------------
def test_correct_invoice_number_clears_same_type_duplicate():
    number = f"INV-C01-{SFX}"
    first = upload_and_wait(f"c01a-{SFX}.pdf", make_pdf(inv_text(number)), "application/pdf")
    second = upload_and_wait(f"c01b-{SFX}.pdf", make_pdf(inv_text(number)), "application/pdf")
    assert first["status"] == second["status"] == "completed"
    # Same type + same number: a real duplicate on both sides.
    assert any(e["code"] == "DUPLICATE_INVOICE" for e in second["errors"]), second["errors"]
    assert any(e["code"] == "DUPLICATE_INVOICE" for e in db.get_document(first["id"])["errors"])

    r = client.patch(
        f"/documents/{first['id']}/correct",
        json={"field": "invoice_number", "value": f"INV-C01-NEW-{SFX}"},
    )
    assert r.status_code == 200, r.text
    assert not any(e["code"] == "DUPLICATE_INVOICE" for e in r.json()["errors"])
    # The stale counterpart must be cleared, not re-flagged (regression).
    other = db.get_document(second["id"])
    assert not any(e["code"] == "DUPLICATE_INVOICE" for e in other["errors"]), other["errors"]


# NEW-BUG-02 -------------------------------------------------------------------
def test_big_pdf_appended_javascript_quarantined_benign_passes(tmp_path):
    benign = make_big_pdf(inv_text(f"INV-C02-{SFX}"))
    evil = benign + b"\n/JavaScript (app.alert(1))\n"
    for name, data in (("benign.pdf", benign), ("evil.pdf", evil)):
        path = tmp_path / name
        path.write_bytes(data)
        head = data[:65536]  # exactly what run_job passes as data
        if name == "benign.pdf":
            security_scan("a.pdf", head, source_path=str(path))  # no raise
        else:
            with pytest.raises(QuarantineError, match="ACTIVE_PDF"):
                security_scan("a.pdf", head, source_path=str(path))
    # End to end: the upload pipeline quarantines it too.
    d = upload_and_wait(f"c02-{SFX}.pdf", evil, "application/pdf")
    assert d["status"] == "quarantined", d


# NEW-BUG-04 -------------------------------------------------------------------
def test_num_places_unit_price_quantity_vs_totals():
    assert _num("10.125") == 10.13  # totals: 2 places, ROUND_HALF_UP
    assert _num("10.125", places=4) == 10.125  # unit price preserved
    assert _num("2.675") == 2.68
    assert _num(10.125, places=4) == 10.125

    items = extract_line_items("Widget | 2.5 | 10.125 | 25.31")
    assert items == [
        {"description": "Widget", "quantity": 2.5, "unit_price": 10.125, "amount": 25.31}
    ]
    # qty x price math reconciles with the preserved price (2.5*10.125=25.3125).
    r = extract_invoice(
        f"Invoice Number: INV-C04-{SFX}\nDescription Quantity Unit Price Amount\n"
        "Widget 2.5 10.125 25.31\nSubtotal: 25.31\nTax: 0.00\nTotal: 25.31\nCurrency: USD",
        use_llm=False,
    )
    assert r["line_items"][0]["unit_price"] == 10.125
    assert r["total"] == 25.31  # totals stay 2-place
    assert not any(e["code"] == "LINE_ITEM_MATH" for e in validate(r)), validate(r)


# NEW-BUG-05 (backend) -----------------------------------------------------------
def test_workers_off_under_rq_unless_explicit_override(monkeypatch):
    monkeypatch.delenv("DISABLE_WORKERS", raising=False)
    monkeypatch.delenv("ENABLE_WORKERS", raising=False)
    monkeypatch.setenv("QUEUE_BACKEND", "rq")
    assert main_mod._workers_enabled() is False
    monkeypatch.setenv("ENABLE_WORKERS", "1")  # explicit override
    assert main_mod._workers_enabled() is True
    monkeypatch.setenv("DISABLE_WORKERS", "1")  # rq_worker.py: always wins
    assert main_mod._workers_enabled() is False
    monkeypatch.delenv("DISABLE_WORKERS")
    monkeypatch.delenv("ENABLE_WORKERS")
    monkeypatch.setenv("QUEUE_BACKEND", "db")
    assert main_mod._workers_enabled() is True

    # start_workers() itself is a no-op under rq (lifespan/import call it).
    monkeypatch.setenv("QUEUE_BACKEND", "rq")
    monkeypatch.setattr(main_mod, "_workers_started", False)
    main_mod.start_workers()
    assert main_mod._workers_started is False


def test_extraction_docstring_auto_detected_by_default():
    import app.extraction as extraction_mod

    assert "auto-detected by default" in extraction_mod.__doc__
    assert "disabled by default" not in extraction_mod.__doc__


# SEC-03 (.xls) ------------------------------------------------------------------
def test_guard_xls_benign_vba_text_passes_macro_storage_quarantined():
    ole_magic = bytes.fromhex("D0CF11E0A1B11AE1")
    # Benign cell text mentioning VBA/Macros: no false positive.
    _guard_xls(ole_magic + "VBA Macros training notes".encode("utf-16-le"))
    security_scan("a.xls", ole_magic + "Learn VBA and Macros".encode("utf-16-le"))
    # Real macro storage / project-stream names still quarantine.
    for marker in (
        b"_VBA_PROJECT",
        "_VBA_PROJECT_CUR".encode("utf-16-le"),
        "PROJECTwm".encode("utf-16-le"),
        "__SRP_0".encode("utf-16-le"),
        _ole_storage_entry("VBA"),
        _ole_storage_entry("Macros"),
    ):
        with pytest.raises(QuarantineError, match="MACRO"):
            _guard_xls(ole_magic + marker)


def test_csv_comma_not_hijacked_by_pipe_item_rows():
    # Regression: Sniffer chose "|" from item rows, leaving label,value
    # rows unsplit -> invoice_number/total null in evaluation cases.
    from app.extraction import extract_invoice
    from app.processing import process_document

    data = (
        b"Invoice Number,INV-CSV-1\nInvoice Date,2026-12-03\nSupplier,Acme\n"
        b"Customer,Care\nCurrency,USD\nGloves | 5 | 177.66 | 888.30\n"
        b"Cable | 5 | 42.50 | 212.50\nSubtotal,1100.80\nTax,110.08\nTotal,1210.88\n"
    )
    text, meta = process_document("inv.csv", data)
    assert meta["delimiter"] == ","
    r = extract_invoice(text, use_llm=False)
    assert r["invoice_number"] == "INV-CSV-1" and r["total"] == 1210.88

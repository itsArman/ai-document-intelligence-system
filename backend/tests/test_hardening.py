"""Hardening-pass tests: degraded OCR, extraction synonyms, API security,
pagination/export/history, batch upload, LLM-fallback mock, large PDF."""

import json
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evaluation"))
import pytest
from app import extraction
from app.extraction import extract_invoice
from app.main import app, sanitise_filename
from app.processing import ocr_available, process_document
from fastapi.testclient import TestClient

INVOICE = """INVOICE
Invoice Number: INV-2026-001
Invoice Date: 2026-12-15
Supplier: Dhaka Traders Ltd
Customer: Care Home Services
Currency: USD
Widget A | 2 | 50.00 | 100.00
Widget B | 1 | 100.00 | 100.00
Subtotal: 200.00
Tax: 20.00
Total: 220.00"""


def make_pdf(text):
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), text, fontsize=11)
    return doc.tobytes()


# ------------------------------------------------------------- extraction
def test_label_synonyms_and_currency_symbol():
    r = extract_invoice(
        "Bill No: B-77\nDate: 15/12/2026\nVendor: Padma Electronics\n"
        "Billed To: City Clinic\nSubtotal: 1,000.00\nVAT (15%): 150.00\n"
        "Amount Payable: ৳1,150.00"
    )
    assert r["invoice_number"] == "B-77"
    assert r["invoice_date"] == "2026-12-15"  # day-first, normalised to ISO
    assert r["supplier_name"] == "Padma Electronics"
    assert r["customer_name"] == "City Clinic"
    assert r["subtotal"] == 1000.0 and r["tax"] == 150.0 and r["total"] == 1150.0
    assert r["currency"] == "BDT"


@pytest.mark.parametrize(
    "raw,iso",
    [
        ("20 Dec 2026", "2026-12-20"),
        ("December 20, 2026", "2026-12-20"),
        ("20/12/2026", "2026-12-20"),
        ("20-12-2026", "2026-12-20"),
        ("2026-12-20", "2026-12-20"),
    ],
)
def test_date_formats(raw, iso):
    assert extract_invoice(f"Invoice Date: {raw}\nTotal: 1.00")["invoice_date"] == iso


def test_grand_total_and_dollar():
    r = extract_invoice("Invoice #: INV-9\nSubtotal: 1,000.00\nTax: 200.50\nGrand Total: $1,200.50")
    assert r["total"] == 1200.50 and r["currency"] == "USD"


def test_ocr_confusions_in_number_and_date():
    r = extract_invoice("invoice Number: 1NV-2026-001\nlnvoice Date: 2026-12-1s\nTotal: 220.00")
    assert r["invoice_number"] == "INV-2026-001"
    assert r["invoice_date"] == "2026-12-15"


def test_glued_names_are_split():
    r = extract_invoice("Supplier:DhakaTradersLtd\nCustomer:CareHomeServices\nTotal: 1.00")
    assert r["supplier_name"] == "Dhaka Traders Ltd"
    assert r["customer_name"] == "Care Home Services"


def test_line_items_ocr_separators():
    r = extract_invoice(
        "Widget A 1 2 1 50.00 1 100.00\nWidget B ↓ 1 ↓ 100.00 ↓ 100.00\nSubtotal: 200.00"
    )
    assert len(r["line_items"]) == 2
    assert r["line_items"][0]["amount"] == 100.0


# ------------------------------------------------------------ LLM fallback
def test_llm_fallback_mocked_and_null_safe(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "ollama")

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"response": json.dumps({"supplier_name": "Mock Traders", "tax": None})}
            ).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=0: FakeResponse())
    # Grounded: "Mock Traders" literally appears in the source text.
    r = extract_invoice(
        "Mock Traders Ltd delivered the goods.\nInvoice Number: INV-LLM\nTotal: 10.00"
    )
    assert r["supplier_name"] == "Mock Traders"
    assert r["_field_meta"]["supplier_name"]["source"] == "llm_local"
    assert r["tax"] is None  # model said null -> stays null, never invented

    def boom(req, timeout=0):
        raise OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    r2 = extract_invoice(
        "Mock Traders Ltd delivered the goods.\nInvoice Number: INV-LLM\nTotal: 10.00"
    )
    assert r2["supplier_name"] is None  # failure -> null, no crash


def test_llm_fallback_disabled_by_default(monkeypatch):
    # Auto-detect default: no Ollama reachable -> rules-only, no fake values.
    monkeypatch.delenv("LLM_FALLBACK", raising=False)
    monkeypatch.delenv("LLM_MODE", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    from app import llm_local

    llm_local.set_transport(None)
    llm_local._status_cache.update(at=0.0, value=None)
    assert extraction.llm_fallback("anything", ["supplier_name"]) == {}
    llm_local._status_cache.update(at=0.0, value=None)


# ------------------------------------------------------------- degraded OCR
@pytest.mark.skipif(not ocr_available(), reason="no OCR engine on this host")
@pytest.mark.parametrize(
    "variant", ["skew_7deg", "rotated_90", "blurred", "low_res", "blur_skew_lowcontrast", "noisy"]
)
def test_degraded_scan_variants(variant):
    from ocr_robustness import make_variants, score_fields

    fname, data = make_variants()[variant]
    text, meta = process_document(fname, data)
    fields = score_fields(extract_invoice(text))
    correct = sum(1 for f in fields.values() if f["correct"])
    assert meta["ocr_pass"]  # chosen pass is recorded
    assert correct >= 8, f"{variant}: only {correct}/9 fields, text={text!r}"
    assert fields["invoice_number"]["correct"] and fields["total"]["correct"]


# ------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_filename_sanitisation():
    assert sanitise_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitise_filename("..\\..\\evil name!.png") == "evil name_.png"
    assert "/" not in sanitise_filename("a/b/c.pdf")


def test_upload_rejects_unsupported_and_empty(client):
    r = client.post(
        "/documents/upload", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]
    )
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "UNSUPPORTED_TYPE"
    r = client.post("/documents/upload", files=[("files", ("x.pdf", b"", "application/pdf"))])
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "EMPTY_FILE"


def test_batch_upload_pagination_filter_export_history(client):
    files = [
        (
            "files",
            (
                f"inv{i}.pdf",
                make_pdf(INVOICE.replace("INV-2026-001", f"INV-BATCH-{i:03d}")),
                "application/pdf",
            ),
        )
        for i in range(10)
    ]
    r = client.post("/documents/upload", files=files)
    assert r.status_code == 202 and len(r.json()["documents"]) == 10
    doc_id = r.json()["documents"][0]["id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        stats0 = client.get("/stats").json()
        if stats0["by_status"].get("completed", 0) >= 10:
            break
        time.sleep(0.5)
    assert client.get(f"/documents/{doc_id}/status").json()["status"] == "completed"

    page = client.get("/documents", params={"limit": 3, "offset": 0, "status": "completed"}).json()
    assert page["total"] >= 10 and len(page["documents"]) == 3

    stats = client.get("/stats").json()
    assert stats["total"] >= 10 and stats["by_status"].get("completed", 0) >= 10
    assert client.get("/ready").json()["status"] == "ready"
    assert client.get("/health").headers.get("x-content-type-options") == "nosniff"

    exported = client.get("/export", params={"format": "json"}).json()
    assert exported["count"] >= 10
    csv_text = client.get("/export", params={"format": "csv"}).text
    assert "invoice_number" in csv_text.splitlines()[0]
    assert "INV-BATCH-000" in csv_text

    fixed = client.patch(f"/documents/{doc_id}/correct", json={"field": "total", "value": 221.5})
    assert fixed.status_code == 200 and fixed.json()["result"]["total"] == 221.5
    bad = client.patch(f"/documents/{doc_id}/correct", json={"field": "result_json", "value": "x"})
    assert bad.status_code == 400
    history = client.get(f"/documents/{doc_id}/history").json()["history"]
    events = [h["event"] for h in history]
    assert "queued" in events and "completed" in events and "correction" in events
    correction = [h for h in history if h["event"] == "correction"][0]
    assert json.loads(correction["detail"])["field"] == "total"


def test_search_validation(client):
    assert client.get("/search", params={"q": "x", "mode": "bogus"}).status_code == 422
    assert client.get("/documents", params={"status": "bogus"}).status_code == 422


def test_large_multipage_pdf():
    import pymupdf

    doc = pymupdf.open()
    for i in range(100):
        doc.new_page().insert_text(
            (50, 50), f"Invoice Number: INV-PAGE-{i}\nTotal: {i}.00", fontsize=11
        )
    text, meta = process_document("big.pdf", doc.tobytes())
    assert meta["pages"] == 100 and "INV-PAGE-99" in text


def test_corrupted_image_and_mismatched_extension():
    with pytest.raises(Exception, match="CORRUPTED"):
        process_document("scan.png", b"not an image at all")
    with pytest.raises(Exception, match="CORRUPTED_OR_MISMATCHED"):
        process_document("fake.pdf", b"\x89PNG\r\n\x1a\nrest")

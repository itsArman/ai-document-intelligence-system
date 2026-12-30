import io
import os
import sys
import tempfile
import time

os.environ["DATABASE_PATH"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["UPLOAD_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from app.extraction import extract_invoice
from app.main import app
from app.processing import ProcessingError, ocr_available, ocr_engine_name, process_document
from app.validation import cross_verify, validate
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
    page = doc.new_page()
    page.insert_text((50, 50), text, fontsize=11)
    return doc.tobytes()


def make_xlsx(rows, sheet="Invoice"):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# --- extraction ---
def test_extract_all_fields():
    r = extract_invoice(INVOICE)
    assert r["invoice_number"] == "INV-2026-001" and r["total"] == 220.0
    assert r["supplier_name"] == "Dhaka Traders Ltd" and len(r["line_items"]) == 2
    assert r["_field_meta"]["total"]["confidence"] >= 0.9


def test_missing_fields_are_null_never_invented():
    r = extract_invoice("Invoice Number: INV-9\nTotal: 10.00")
    assert r["supplier_name"] is None and r["tax"] is None and r["currency"] is None


def test_line_item_x_format():
    r = extract_invoice("Cable 3 x 10.00 = 30.00\nSubtotal: 30.00\nTax: 0.00\nTotal: 30.00")
    assert r["line_items"][0]["amount"] == 30.0


# --- validation ---
def test_validation_clean():
    assert validate(extract_invoice(INVOICE)) == []


def test_validation_total_mismatch_and_missing():
    bad = extract_invoice("Invoice Number: INV-2\nSubtotal: 100.00\nTax: 10.00\nTotal: 999.00")
    codes = {e["code"] for e in validate(bad)}
    assert "TOTAL_MISMATCH" in codes and "MISSING_FIELD" in codes


def test_validation_duplicate():
    inv = extract_invoice(INVOICE)
    assert any(e["code"] == "DUPLICATE_INVOICE" for e in validate(inv, {"INV-2026-001"}))


def test_cross_verify_mismatch_pdf_vs_excel():
    a = extract_invoice(INVOICE)
    b = extract_invoice(INVOICE.replace("Total: 220.00", "Total: 225.00"))
    assert any(e["field"] == "total" for e in cross_verify(a, b))
    assert cross_verify(a, extract_invoice(INVOICE)) == []


# --- processing ---
def test_pdf_digital_text():
    text, meta = process_document("inv.pdf", make_pdf(INVOICE))
    assert "INV-2026-001" in text and meta["pages"] == 1


def test_pdf_multipage():
    import pymupdf

    doc = pymupdf.open()
    for i in range(5):
        doc.new_page().insert_text(
            (50, 50), f"Page {i} Invoice Number: INV-{i} Total: 1.00", fontsize=11
        )
    text, meta = process_document("multi.pdf", doc.tobytes())
    assert meta["pages"] == 5


def test_spreadsheet_multisheet_and_csv():
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Main"
    ws.append(["Invoice Number", "INV-77"])
    ws.append(["Total", "500.00"])
    ws2 = wb.create_sheet("Extra")
    ws2.append(["Supplier", "Acme Ltd"])
    buf = io.BytesIO()
    wb.save(buf)
    text, meta = process_document("inv.xlsx", buf.getvalue())
    assert meta["sheets"] == ["Main", "Extra"]
    assert extract_invoice(text)["invoice_number"] == "INV-77"
    text2, _ = process_document("inv.csv", b"Invoice Number,INV-88\nTotal,42.00\n")
    assert extract_invoice(text2)["total"] == 42.0


def test_corrupted_and_unsupported_and_empty():
    with pytest.raises(ProcessingError):
        process_document("bad.pdf", b"not a pdf at all")
    with pytest.raises(ProcessingError):
        process_document("bad.xlsx", b"\x00\x01garbage")
    with pytest.raises(ProcessingError):
        process_document("x.exe", b"MZ")
    with pytest.raises(ProcessingError):
        process_document("x.pdf", b"")


def make_invoice_image():
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    except Exception:
        font = ImageFont.load_default(size=28)
    img = Image.new("RGB", (1100, 640), "white")
    d = ImageDraw.Draw(img)
    y = 40
    for ln in INVOICE.splitlines():
        d.text((60, y), ln, fill="black", font=font)
        y += 52
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_ocr_path():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (900, 200), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 80), "Invoice Number: INV-OCR-1 Total: 99.00", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    if ocr_available():
        assert ocr_engine_name() in ("rapidocr-onnxruntime", "tesseract")
        text, meta = process_document("scan.png", buf.getvalue())
        assert "INV" in text.upper()
        # With Tesseract ben+eng present the merged engine may win; all are valid.
        assert meta["ocr_engine"] in (
            ocr_engine_name(),
            "rapidocr+tesseract-ben+eng-merged",
            "tesseract-ben+eng",
        )
    else:
        assert ocr_engine_name() is None
        with pytest.raises(ProcessingError, match="OCR_UNAVAILABLE"):
            process_document("scan.png", buf.getvalue())
    with pytest.raises(ProcessingError):
        process_document("scan.png", b"not an image")


@pytest.mark.skipif(not ocr_available(), reason="no OCR engine on this host")
def test_ocr_labelled_invoice_image_fields():
    text, _ = process_document("scan.png", make_invoice_image())
    r = extract_invoice(text)
    assert r["invoice_number"] == "INV-2026-001" and r["total"] == 220.0
    assert r["supplier_name"] == "Dhaka Traders Ltd" and len(r["line_items"]) == 2


@pytest.mark.skipif(not ocr_available(), reason="no OCR engine on this host")
def test_scanned_pdf_ocr():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(pymupdf.Rect(40, 40, 555, 340), stream=make_invoice_image())
    text, meta = process_document("scanned.pdf", doc.tobytes())
    assert meta["ocr_pages"] == 1
    r = extract_invoice(text)
    assert r["invoice_number"] == "INV-2026-001" and r["total"] == 220.0


# --- API end-to-end ---
def _wait(client, doc_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed"):
            return d
        time.sleep(0.3)
    raise AssertionError("document did not finish")


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_api_upload_status_result_search_correct(client):
    r = client.post(
        "/documents/upload",
        files=[
            ("files", ("inv.pdf", make_pdf(INVOICE), "application/pdf")),
            (
                "files",
                (
                    "inv2.xlsx",
                    make_xlsx(
                        [
                            ["Invoice Number", "INV-2026-002"],
                            ["Supplier", "Acme"],
                            ["Invoice Date", "2026-12-16"],
                            ["Total", "500.00"],
                        ]
                    ),
                    "application/octet-stream",
                ),
            ),
        ],
    )
    assert r.status_code == 202
    docs = r.json()["documents"]
    assert len(docs) == 2
    first = _wait(client, docs[0]["id"])
    _wait(client, docs[1]["id"])
    assert first["status"] == "completed" and first["result"]["total"] == 220.0
    assert client.get(f"/documents/{docs[0]['id']}/status").json()["status"] == "completed"
    kw = client.get("/search", params={"q": "Dhaka Traders"}).json()
    assert kw["results"] and kw["mode"] == "keyword"
    sem = client.get("/search", params={"q": "invoice total supplier", "mode": "semantic"}).json()
    assert sem["mode"] in ("semantic_tfidf", "semantic_embeddings") and sem["results"]
    fixed = client.patch(
        f"/documents/{docs[1]['id']}/correct", json={"field": "customer_name", "value": "Fixed Co"}
    ).json()
    assert fixed["result"]["customer_name"] == "Fixed Co"


def test_api_failed_then_reprocess_and_404(client):
    r = client.post("/documents/upload", files=[("files", ("bad.pdf", b"junk", "application/pdf"))])
    doc_id = r.json()["documents"][0]["id"]
    assert _wait(client, doc_id)["status"] == "failed"
    assert client.post(f"/documents/{doc_id}/reprocess").status_code == 202
    assert client.get("/documents/nope").status_code == 404
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["ocr_available"] == ocr_available() and health["ocr_engine"] == ocr_engine_name()

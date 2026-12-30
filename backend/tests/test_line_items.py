"""Line-item name extraction: table rows, x/@ format, spreadsheet item
tables, Bangla items, header blocks, stop-at-subtotal, export names."""

import csv
import io
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.extraction import extract_invoice, extract_line_items
from app.main import app
from app.processing import process_document
from app.validation import validate
from fastapi.testclient import TestClient

client = TestClient(app)


def names(items):
    return [i["description"] for i in items]


def test_x_at_format_dataset_layout():
    # The 2000-document dataset prints items exactly like this; the old
    # parser recognised none of them, so names never appeared.
    items = extract_line_items(
        "Line Items:\nMouse H x12 @ 312.03 = 3,744.36\nDesk Lamp W x9 @ 377.33 = 3,395.97"
    )
    assert names(items) == ["Mouse H", "Desk Lamp W"]
    assert items[0] == {
        "description": "Mouse H",
        "quantity": 12.0,
        "unit_price": 312.03,
        "amount": 3744.36,
    }


def test_plain_table_rows_serial_currency_whole_prices():
    items = extract_line_items(
        "1. Cotton Shirt (Blue)  2  750  1500\n"
        "2) Rice & Oil Combo 3 1,250.50 3,751.50\n"
        "3. Notebook 5 ৳120 ৳600"
    )
    assert names(items) == ["Cotton Shirt (Blue)", "Rice & Oil Combo", "Notebook"]
    assert items[0]["unit_price"] == 750.0 and items[2]["amount"] == 600.0


def test_header_block_columns_and_stop_at_subtotal():
    r = extract_invoice(
        "Invoice Number: INV-7\nInvoice Date: 2026-12-15\nSupplier: Acme\n"
        "Description Quantity Unit Price Amount\n"
        "Widget A 2 50 100\nWidget B 1 100 100\n"
        "Subtotal: 200.00\nTax: 20.00\nTotal: 220.00"
    )
    assert names(r["line_items"]) == ["Widget A", "Widget B"]
    assert validate(r) == []


def test_header_qty_amount_only_and_name_amount_rows():
    items = extract_line_items(
        "Item Qty Amount\nWidget A 2 100.00\nWidget B 3 150.00\nSubtotal: 250.00"
    )
    assert names(items) == ["Widget A", "Widget B"]
    assert items[0]["quantity"] == 2.0 and items[0]["unit_price"] is None
    items = extract_line_items("Line Items:\nService Charge 500.00\nConsulting 2 1000.00")
    assert names(items) == ["Service Charge", "Consulting"]
    assert items[0]["amount"] == 500.0 and items[0]["quantity"] is None


def test_bangla_items_header_and_digits():
    items = extract_line_items("পণ্যের নাম পরিমাণ দর মোট\nচাল ২ ৬০ ১২০\nডাল ১ ১৪০ ১৪০\nসর্বমোট ২৬০")
    assert names(items) == ["চাল", "ডাল"]
    assert items[0]["quantity"] == 2.0 and items[0]["amount"] == 120.0
    items = extract_line_items("চাল ৫ কেজি ২ ৬০.০০ ১২০.০০")
    assert names(items) == ["চাল 5 কেজি"]


def test_existing_pipe_and_qty_x_formats_still_work():
    assert names(extract_line_items("Widget A | 2 | 50.00 | 100.00")) == ["Widget A"]
    items = extract_line_items("Cable 3 x 10.00 = 30.00")
    assert items == [{"description": "Cable", "quantity": 3.0, "unit_price": 10.0, "amount": 30.0}]
    # qty of 1 in a plain row is a quantity, not an OCR pipe
    items = extract_line_items("Widget B 1 100 100")
    assert items[0]["quantity"] == 1.0 and items[0]["amount"] == 100.0
    # label/date lines never become items
    assert extract_line_items("তারিখ: ১৫/১২/২০২৬\nTotal: 220.00") == []


def _xlsx(rows, sheet="Invoice"):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet
    for r in rows:
        ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_spreadsheet_item_table_header_rows():
    data = _xlsx(
        [
            ["Invoice Number", "INV-XL-1"],
            ["Supplier", "Acme"],
            ["Description", "Quantity", "Unit Price", "Amount"],
            ["Cleaning Kit K", 10, 350.79, 3507.9],
            ["Toner Cartridge B", 12, 57.46, 689.52],
            ["Subtotal", 4197.42],
            ["Total", 4197.42],
        ]
    )
    text, _ = process_document("inv.xlsx", data)
    r = extract_invoice(text)
    assert names(r["line_items"]) == ["Cleaning Kit K", "Toner Cartridge B"]
    assert r["line_items"][0]["amount"] == 3507.9
    # item rows do not duplicate as dynamic extra fields
    assert "Cleaning Kit K" not in r["extra_fields"]


def test_spreadsheet_bangla_header_and_csv_table():
    data = _xlsx(
        [
            ["পণ্যের নাম", "পরিমাণ", "দর", "মোট"],
            ["চাল", 2, 60, 120],
            ["ডাল", 1, 140, 140],
        ]
    )
    text, _ = process_document("inv.xlsx", data)
    assert names(extract_invoice(text)["line_items"]) == ["চাল", "ডাল"]
    csv_data = b"Item,Qty,Rate,Amount\nWidget A,2,50,100\nWidget B,1,100,100\n"
    text, _ = process_document("inv.csv", csv_data)
    assert names(extract_invoice(text)["line_items"]) == ["Widget A", "Widget B"]


def test_export_has_readable_item_names():
    import pymupdf

    doc_pdf = pymupdf.open()
    page = doc_pdf.new_page()
    page.insert_text(
        (50, 50),
        "Invoice Number: INV-ITEMS-1\nInvoice Date: 2026-12-15\nSupplier: Acme\n"
        "Line Items:\nMouse H x12 @ 312.03 = 3,744.36\nDesk Lamp W x9 @ 377.33 = 3,395.97\n"
        "Subtotal: 7,140.33\nTax: 0.00\nTotal: 7,140.33",
        fontsize=11,
    )
    up = client.post(
        "/documents/upload",
        files=[("files", ("items.pdf", doc_pdf.tobytes(), "application/pdf"))],
    )
    assert up.status_code in (200, 201, 202)
    doc_id = up.json()["documents"][0]["id"]
    for _ in range(50):
        doc = client.get(f"/documents/{doc_id}").json()
        if doc["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert names(doc["result"]["line_items"]) == ["Mouse H", "Desk Lamp W"]
    rows = list(
        csv.DictReader(
            io.StringIO(client.get("/export", params={"format": "csv"}).content.decode("utf-8-sig"))
        )
    )
    row = next(r for r in rows if r["document_id"] == doc_id)
    assert row["item_names"] == "Mouse H; Desk Lamp W"
    assert "Mouse H" in row["line_items"]

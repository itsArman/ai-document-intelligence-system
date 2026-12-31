"""Formatted XLSX export + readable CSV column order / flattened text."""

import csv
import io
import os
import sys
import tempfile
import time
from datetime import date, datetime

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.main import EXPORT_CORE_COLUMNS, app
from fastapi.testclient import TestClient
from openpyxl import load_workbook

client = TestClient(app)


def _upload_pdf(name, text):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), text, fontsize=11)
    up = client.post(
        "/documents/upload",
        files=[("files", (name, doc.tobytes(), "application/pdf"))],
    )
    assert up.status_code in (200, 201, 202)
    doc_id = up.json()["documents"][0]["id"]
    for _ in range(100):
        got = client.get(f"/documents/{doc_id}").json()
        if got["status"] in ("completed", "failed"):
            return doc_id, got
        time.sleep(0.2)
    raise AssertionError("document did not finish")


GOOD = (
    "Invoice Number: INV-XLSX-1\nInvoice Date: 2026-12-15\nSupplier: Acme Ltd\n"
    "Customer: Buyer Co\nLine Items:\nMouse x2 @ 50.00 = 100.00\n"
    "Subtotal: 100.00\nTax: 10.00\nTotal: 110.00\nCurrency: USD"
)
INCOMPLETE = "Invoice Number: INV-XLSX-2\nTotal: 55.00"


def _seed():
    good_id, good = _upload_pdf("xlsx-good.pdf", GOOD)
    bad_id, bad = _upload_pdf("xlsx-incomplete.pdf", INCOMPLETE)
    assert good["status"] == "completed" and bad["manual_review"]
    return good_id, bad_id


def test_xlsx_export_formatted_and_typed():
    good_id, bad_id = _seed()
    res = client.get("/export", params={"format": "xlsx", "ids": f"{good_id},{bad_id}"})
    assert res.status_code == 200
    assert "invoice-results-selected.xlsx" in res.headers["content-disposition"]
    ws = load_workbook(io.BytesIO(res.content)).active
    headers = [c.value for c in ws[1]]
    assert headers[: len(EXPORT_CORE_COLUMNS)] == [
        c.replace("_", " ").title() for c in EXPORT_CORE_COLUMNS
    ]
    assert headers[-1] == "Extracted Text"
    assert ws.freeze_panes == "A2"
    assert ws.auto_filter.ref.startswith("A1:")
    assert ws.column_dimensions["A"].width == 18  # invoice_number
    from openpyxl.utils import get_column_letter

    assert ws.column_dimensions[get_column_letter(len(headers))].width == 70
    assert ws[1][0].font.bold and ws[1][0].fill.fgColor.rgb.endswith("1F4E79")
    assert ws.row_dimensions[2].height == 18
    col = {name: i for i, name in enumerate(headers)}
    row = [c.value for c in ws[2]]
    assert row[col["Invoice Number"]] == "INV-XLSX-1"
    assert isinstance(row[col["Invoice Date"]], (date, datetime))
    assert row[col["Total"]] == 110.0
    assert ws[2][col["Total"]].number_format == "#,##0.00"
    assert not ws[2][col["Extracted Text"]].alignment.wrap_text  # wrap OFF
    assert "\n" in row[col["Extracted Text"]]  # full text kept in XLSX
    review_cell = ws[3][col["Manual Review"]]
    assert review_cell.value is True
    assert review_cell.fill.fgColor.rgb.endswith("FCE5CD")
    assert ws.max_row == 3  # header + exactly the 2 selected


def test_csv_core_columns_first_and_text_flattened():
    good_id, _ = _seed()
    res = client.get("/export", params={"format": "csv", "ids": good_id})
    assert res.status_code == 200
    rows = list(csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))))
    assert list(rows[0].keys())[: len(EXPORT_CORE_COLUMNS)] == EXPORT_CORE_COLUMNS
    assert list(rows[0].keys())[-1] == "extracted_text"
    text = rows[0]["extracted_text"]
    assert "\n" not in text and " | " in text
    assert "Invoice Number: INV-XLSX-1" in text
    js = client.get("/export", params={"format": "json", "ids": good_id}).json()
    assert "\n" in js["results"][0]["extracted_text"]  # JSON unchanged
    assert list(js["results"][0].keys())[: len(EXPORT_CORE_COLUMNS)] == EXPORT_CORE_COLUMNS

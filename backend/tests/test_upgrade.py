"""Bangla extraction, extra invoice fields, all-documents CSV export,
2000-file batch upload with parallel workers."""

import csv
import io
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import main as main_mod
from app.extraction import extract_invoice
from app.main import app
from app.validation import validate
from fastapi.testclient import TestClient

client = TestClient(app)

BANGLA = """ইনভয়েস নম্বর: INV-BN-001
তারিখ: ১৫/১২/২০২৬
সরবরাহকারী: ঢাকা ট্রেডার্স লিমিটেড
ক্রেতা: কেয়ার হোম সার্ভিসেস
মুদ্রা: টাকা
উপমোট: ২০০.০০
ভ্যাট: ২০.০০
ছাড়: ১০.০০
সর্বমোট: ২১০.০০
ব্যাংক: সোনালী ব্যাংক"""


def test_bangla_digital_text_extraction():
    r = extract_invoice(BANGLA)
    assert r["invoice_number"] == "INV-BN-001"
    assert r["invoice_date"] == "2026-12-15"
    assert r["supplier_name"] == "ঢাকা ট্রেডার্স লিমিটেড"
    assert r["customer_name"] == "কেয়ার হোম সার্ভিসেস"
    assert (r["subtotal"], r["tax"], r["discount"], r["total"]) == (200, 20, 10, 210)
    assert r["currency"] == "BDT"
    assert r["extra_fields"]["ব্যাংক"] == "সোনালী ব্যাংক"
    assert validate(r) == []  # 200 + 20 - 10 == 210


def test_seller_buyer_tax_amount_and_us_date():
    r = extract_invoice(
        "Invoice No: INV-9\nDate: 12/25/2026\nSeller: Acme Ltd\nBuyer: Beta Co\n"
        "Net Amount: 100.00\nTax Amount: 15.00\nAmount Payable: 115.00"
    )
    assert r["supplier_name"] == "Acme Ltd"
    assert r["customer_name"] == "Beta Co"
    assert r["tax"] == 15.0 and r["total"] == 115.0
    assert r["invoice_date"] == "2026-12-25"  # 25 cannot be a month -> MM/DD


def test_new_invoice_fields_and_extra_fields():
    r = extract_invoice(
        "Invoice Number: INV-10\nInvoice Date: 2026-12-15\nDue Date: 2027-01-15\n"
        "PO Number: PO-99\nSupplier: Acme Ltd\nSupplier Address: Road 1, Dhaka\n"
        "Phone: +880 1712-345678\nEmail: sales@acme.example\nTIN: 123456789\n"
        "Customer: Beta Co\nCustomer Address: Road 2, Chattogram\n"
        "Subtotal: 100.00\nTax: 10.00\nDiscount: 5.00\nShipping: 20.00\n"
        "Total: 125.00\nPaid: 25.00\nBalance Due: 100.00\n"
        "Payment Terms: Net 30\nWarranty: 1 year\nCurrency: USD"
    )
    assert r["due_date"] == "2027-01-15" and r["po_number"] == "PO-99"
    assert r["supplier_address"] == "Road 1, Dhaka"
    assert r["supplier_email"] == "sales@acme.example"
    assert r["tax_id"] == "123456789"
    assert (r["discount"], r["shipping_charge"]) == (5, 20)
    assert (r["amount_paid"], r["balance_due"]) == (25, 100)
    assert r["payment_terms"] == "Net 30"
    assert r["extra_fields"]["Warranty"] == "1 year"
    assert validate(r) == []  # 100+10-5+20=125, 125-25=100


def test_export_all_csv_includes_every_status_and_text():
    ok = client.post(
        "/documents/upload",
        files=[
            ("files", ("bn.csv", BANGLA.encode(), "text/csv")),
            ("files", ("empty.csv", b"", "text/csv")),
        ],
    )
    assert ok.status_code == 202  # per-file failure, batch not rejected
    deadline = time.time() + 60
    while time.time() < deadline:
        stats = client.get("/stats").json()
        done = stats["by_status"].get("completed", 0) + stats["by_status"].get("failed", 0)
        if done >= stats["total"]:
            break
        time.sleep(0.5)
    res = client.get("/export", params={"format": "csv"})
    assert res.status_code == 200
    assert res.content.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    rows = list(csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))))
    assert len(rows) == stats["total"]  # ALL documents, no cap, every status
    assert "extracted_text" in rows[0] and "extra_fields" in rows[0]
    bn = [r for r in rows if r["filename"] == "bn.csv"]
    assert bn and "ঢাকা ট্রেডার্স" in bn[0]["extracted_text"]
    assert bn[0]["total"] == "210.0" and bn[0]["status"] == "completed"
    assert any(r["status"] == "failed" for r in rows)
    js = client.get("/export", params={"format": "json"}).json()
    assert js["count"] == len(rows)


def test_batch_500_upload_parallel_and_limit():
    assert main_mod.MAX_FILES == 2000
    files = []
    for i in range(500):
        body = (
            f"Invoice Number,INV-BATCH-{i:04d}\nInvoice Date,2026-12-15\n"
            f"Supplier,Batch Co {i}\nCustomer,Buyer Co\nSubtotal,100.00\n"
            f"Tax,10.00\nTotal,110.00\nCurrency,USD\n"
        ).encode()
        files.append(("files", (f"batch-{i:04d}.csv", body, "text/csv")))
    before = client.get("/stats").json()["total"]
    res = client.post("/documents/upload", files=files)
    assert res.status_code == 202 and res.json()["count"] == 500
    deadline = time.time() + 180
    while time.time() < deadline:
        stats = client.get("/stats").json()
        done = stats["by_status"].get("completed", 0) + stats["by_status"].get("failed", 0)
        if stats["total"] >= before + 500 and done >= stats["total"]:
            break
        time.sleep(1)
    stats = client.get("/stats").json()
    assert stats["total"] == before + 500
    assert stats["by_status"].get("queued", 0) == 0
    assert stats["by_status"].get("processing", 0) == 0
    rows = list(
        csv.DictReader(
            io.StringIO(client.get("/export", params={"format": "csv"}).content.decode("utf-8-sig"))
        )
    )
    assert len(rows) == stats["total"]  # export covers the whole batch + prior


def test_over_limit_batch_rejected_clearly(monkeypatch):
    monkeypatch.setattr(main_mod, "MAX_FILES", 5)
    files = [("files", (f"x{i}.csv", b"a,b\n", "text/csv")) for i in range(6)]
    res = client.post("/documents/upload", files=files)
    assert res.status_code == 400
    assert "max 5 files per upload, got 6" in res.text


def _wait_done(doc_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed"):
            return d
        time.sleep(0.5)
    raise AssertionError("document did not finish")


def test_review_correction_clears_manual_review_and_original_served():
    body = (
        b"Invoice Number,INV-REVIEW-1\nInvoice Date,2026-12-15\n"
        b"Supplier,Review Co\nCustomer,Buyer Co\nSubtotal,100.00\n"
        b"Tax,10.00\nTotal,999.00\nCurrency,USD\n"
    )
    res = client.post("/documents/upload", files=[("files", ("review.csv", body, "text/csv"))])
    doc_id = res.json()["documents"][0]["id"]
    d = _wait_done(doc_id)
    assert d["manual_review"] is True
    assert any(e["code"] == "TOTAL_MISMATCH" for e in d["errors"])
    # original file endpoint: content + type, 404, traversal-safe id
    orig = client.get(f"/documents/{doc_id}/original")
    assert orig.status_code == 200 and b"INV-REVIEW-1" in orig.content
    assert "text/csv" in orig.headers["content-type"]
    assert client.get("/documents/nope/original").status_code == 404
    assert client.get("/documents/..%2f..%2fetc/original").status_code in (404, 410)
    # still-invalid correction keeps the flag with updated errors
    bad = client.patch(f"/documents/{doc_id}/correct", json={"field": "total", "value": 500}).json()
    assert bad["manual_review"] is True
    assert any(e["code"] == "TOTAL_MISMATCH" for e in bad["errors"])
    # fixing total clears manual review automatically
    fixed = client.patch(
        f"/documents/{doc_id}/correct", json={"field": "total", "value": 110}
    ).json()
    assert fixed["manual_review"] is False
    assert fixed["errors"] == []
    history = client.get(f"/documents/{doc_id}/history").json()["history"]
    assert sum(1 for h in history if h["event"] == "correction") == 2


def test_detail_by_id_survives_falling_out_of_first_page():
    """Dashboard detail panel is keyed by ID: a document pushed out of the
    latest-50 list page by newer uploads must stay fetchable by ID, and
    offset pagination (Load more) must reach it without overlap."""
    files = []
    for i in range(55):
        body = (
            f"invoice_number,invoice_date,supplier_name,subtotal,tax,total,currency\n"
            f"INV-PAGE-{i:03d},2026-12-15,Page Co,100,10,110,USD\n"
        ).encode()
        files.append(("files", (f"page-{i:03d}.csv", body, "text/csv")))
    created = client.post("/documents/upload", files=files).json()["documents"]
    assert len(created) == 55
    oldest_id = created[0]["id"]
    first = client.get("/documents", params={"limit": 50, "offset": 0}).json()
    assert first["total"] >= 55
    assert oldest_id not in {d["id"] for d in first["documents"]}
    # get-by-id still returns the full detail for the panel
    detail = client.get(f"/documents/{oldest_id}")
    assert detail.status_code == 200
    assert detail.json()["filename"] == "page-000.csv"
    # Load-more page reaches it, disjoint from page 1
    rest = client.get("/documents", params={"limit": 50, "offset": 50}).json()["documents"]
    assert oldest_id in {d["id"] for d in rest}
    assert not ({d["id"] for d in rest} & {d["id"] for d in first["documents"]})


def test_export_selected_only_those_rows():
    ids = []
    for i in range(3):
        body = (
            f"Invoice Number,INV-SEL-{i}\nInvoice Date,2026-12-15\nSupplier,Sel Co\n"
            "Customer,Buyer\nSubtotal,100.00\nTax,10.00\nTotal,110.00\nCurrency,USD\n"
        ).encode()
        res = client.post(
            "/documents/upload", files=[("files", (f"sel-{i}.csv", body, "text/csv"))]
        )
        ids.append(res.json()["documents"][0]["id"])
    deadline = time.time() + 60
    while time.time() < deadline:
        if all(client.get(f"/documents/{i}").json()["status"] == "completed" for i in ids):
            break
        time.sleep(0.5)
    picked = [ids[2], ids[0]]  # order preserved, middle one excluded
    js = client.get("/export", params={"format": "json", "ids": ",".join(picked)}).json()
    assert js["count"] == 2
    assert [r["document_id"] for r in js["results"]] == picked
    assert all("extracted_text" in r and "INV-SEL" in r["extracted_text"] for r in js["results"])
    csv_res = client.get("/export", params={"format": "csv", "ids": ",".join(picked)})
    assert csv_res.content.startswith(b"\xef\xbb\xbf")  # BOM kept for selected too
    assert "selected" in csv_res.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(csv_res.content.decode("utf-8-sig"))))
    assert [r["document_id"] for r in rows] == picked
    # unknown ids ignored, duplicates deduped
    js = client.get(
        "/export", params={"format": "json", "ids": f"{ids[1]},no-such-id,{ids[1]}"}
    ).json()
    assert js["count"] == 1 and js["results"][0]["document_id"] == ids[1]
    # empty / over-cap selections are clear 400s, never a silent export-all
    assert client.get("/export", params={"ids": " , "}).status_code == 400
    many = ",".join(f"id-{i}" for i in range(5001))
    assert client.get("/export", params={"ids": many}).status_code == 400


def test_bangla_ocr_status_reason_in_health():
    h = client.get("/health").json()
    assert h["bangla_ocr"]["available"] == h["bangla_ocr_available"]
    assert h["bangla_ocr"]["reason"] in (
        "ready",
        "tesseract_not_installed",
        "ben_data_missing",
    )

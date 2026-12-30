"""Bangla/English OCR merge, recharge labels, dynamic fields, clear-all."""

import csv
import io
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.extraction import extract_invoice
from app.main import app
from app.processing import _merge_boxes
from fastapi.testclient import TestClient

client = TestClient(app)

RECHARGE = """মোবাইল রিচার্জ সফল
Mahidul
01335-169622
পরিমাণ $160.00
খরচ চ0
ট্রানজেকশন আইডি 76BQY54T
সময় 16 নভেম্বর 2026, 10:52 AM
সর্বমোট ৮160.00"""


def _box(x, yc, text, src, conf=0.9, w=80, h=30):
    return {
        "x": x,
        "y": yc - h / 2,
        "w": w,
        "h": h,
        "yc": yc,
        "text": text,
        "conf": conf,
        "src": src,
    }


def test_merge_bangla_and_english_in_place():
    rapid = [
        _box(200, 100, "t160.00", "rapid"),
        _box(200, 200, "76BQY54T", "rapid"),
        _box(0, 300, "NN 16 NCgA 2026, 10:52 AM", "rapid", w=400),
    ]
    tess = [
        _box(0, 100, "পরিমাণ", "tess"),
        _box(200, 100, "$160.00", "tess"),
        _box(0, 200, "ট্রানজেকশন", "tess"),
        _box(90, 200, "আইডি", "tess", w=50),
        _box(200, 200, "76BQY54T", "tess"),
        _box(0, 300, "সময়", "tess", w=50),
        _box(60, 300, "16", "tess", w=30),
        _box(100, 300, "নভেম্বর", "tess", w=90),
        _box(200, 300, "2026,", "tess", w=70),
        _box(280, 300, "10:52", "tess", w=60),
        _box(350, 300, "AM", "tess", w=40),
    ]
    merged = _merge_boxes(rapid, tess)
    assert merged.splitlines() == [
        "পরিমাণ ৳160.00",
        "ট্রানজেকশন আইডি 76BQY54T",
        "সময় 16 নভেম্বর 2026, 10:52 AM",
    ]


def test_bangla_recharge_extraction():
    r = extract_invoice(RECHARGE)
    assert r["invoice_number"] == "76BQY54T"  # ট্রানজেকশন আইডি
    assert r["invoice_date"] == "2026-11-16"  # 16 নভেম্বর 2026
    assert r["customer_name"] == "Mahidul"
    assert r["subtotal"] == 160.0  # পরিমাণ, $ was a ৳ misread
    assert r["shipping_charge"] == 0.0  # খরচ চ0
    assert r["total"] == 160.0  # সর্বমোট ৮160.00, not 8160
    assert r["currency"] == "BDT"
    assert r["extra_fields"]["মোবাইল নম্বর"] == "01335-169622"
    assert r["fields"]["মোবাইল নম্বর"] == "01335-169622"
    assert "supplier_name" not in r["fields"]  # absent field simply absent


def _upload(name, body):
    res = client.post("/documents/upload", files=[("files", (name, body, "text/csv"))])
    assert res.status_code == 202
    doc_id = res.json()["documents"][0]["id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed"):
            return d
        time.sleep(0.3)
    raise AssertionError("did not finish")


def test_dynamic_fields_union_export_add_remove_search():
    a = _upload(
        "dyn-a.csv",
        "Invoice Number,INV-DYN-A\nInvoice Date,2026-12-15\nSupplier,Dyn Co\n"
        "Total,110.00\nCurrency,USD\nব্যাংক,সোনালী ব্যাংক\nWarranty,1 year\n".encode(),
    )
    b = _upload(
        "dyn-b.csv",
        b"Invoice Number,INV-DYN-B\nInvoice Date,2026-12-15\nSupplier,Dyn Co\n"
        b"Total,220.00\nCurrency,USD\nBranch Code,1234\n",
    )
    assert a["result"]["extra_fields"]["ব্যাংক"] == "সোনালী ব্যাংক"
    # union columns across mixed docs, blank where absent, BOM, text last-ish
    res = client.get("/export", params={"format": "csv", "ids": f"{a['id']},{b['id']}"})
    assert res.content.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(res.content.decode("utf-8-sig"))))
    assert rows[0]["ব্যাংক"] == "সোনালী ব্যাংক" and rows[0]["Branch Code"] == ""
    assert rows[1]["Branch Code"] == "1234" and rows[1]["ব্যাংক"] == ""
    assert list(rows[0].keys())[-1] == "extracted_text"
    # search covers dynamic values
    hits = client.get("/search", params={"q": "সোনালী"}).json()["results"]
    assert any(h["document"]["id"] == a["id"] for h in hits)
    # add a custom field, persists + audit history
    updated = client.patch(
        f"/documents/{a['id']}/correct",
        json={"field": "রেফারেন্স", "value": "REF-77"},
    ).json()
    assert updated["result"]["extra_fields"]["রেফারেন্স"] == "REF-77"
    assert updated["result"]["fields"]["রেফারেন্স"] == "REF-77"
    # remove it again
    updated = client.patch(
        f"/documents/{a['id']}/correct",
        json={"field": "রেফারেন্স", "action": "remove"},
    ).json()
    assert "রেফারেন্স" not in updated["result"]["extra_fields"]
    assert "রেফারেন্স" not in updated["result"]["fields"]
    history = client.get(f"/documents/{a['id']}/history").json()["history"]
    corrections = [h for h in history if h["event"] == "correction"]
    assert len(corrections) == 2
    assert "রেফারেন্স" in corrections[0]["detail"]


def test_delete_selected_and_clear_all():
    a = _upload("del-a.csv", b"Invoice Number,INV-DEL-A\nTotal,10.00\n")
    b = _upload("del-b.csv", b"Invoice Number,INV-DEL-B\nTotal,20.00\n")
    # originals exist before delete
    assert client.get(f"/documents/{a['id']}/original").status_code == 200
    res = client.post("/documents/delete-selected", json={"ids": [a["id"], "nope"]})
    assert res.json()["deleted"] == 1
    assert client.get(f"/documents/{a['id']}").status_code == 404
    assert client.get(f"/documents/{b['id']}").status_code == 200
    # clear-all requires explicit confirm
    assert client.request("DELETE", "/documents", json={}).status_code == 400
    assert client.get("/stats").json()["total"] > 0
    res = client.request("DELETE", "/documents", json={"confirm": True})
    assert res.status_code == 200 and res.json()["deleted"] >= 1
    assert client.get("/stats").json()["total"] == 0
    assert client.get("/documents").json()["total"] == 0
    js = client.get("/export", params={"format": "json"}).json()
    assert js["count"] == 0
    # leave the shared test DB usable for later test files
    _upload("after-clear.csv", b"Invoice Number,INV-AFTER\nTotal,1.00\n")

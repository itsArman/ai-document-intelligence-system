"""Security guard tests: headers/host/size, quarantine, CSV injection,
audit log, XSS-as-text, traversal, secret scan. No access key exists by
design — a test pins that the API works with zero credentials."""

import io
import os
import struct
import sys
import tempfile
import time
import zipfile
import zlib

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from app import db
from app.main import app
from app.processing import QuarantineError, security_scan
from app.security import csv_safe, host_allowed
from fastapi.testclient import TestClient

client = TestClient(app)


def wait_status(doc_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed", "quarantined"):
            return d
        time.sleep(0.2)
    raise AssertionError("document never finished")


def upload(name, data, ctype="application/octet-stream"):
    r = client.post("/documents/upload", files=[("files", (name, data, ctype))])
    assert r.status_code == 202, r.text
    return r.json()["documents"][0]["id"]


def test_zero_credential_access_and_headers():
    r = client.get("/health")  # no key/header of any kind
    assert r.status_code == 200
    assert "no access key" in r.json()["security_guard"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["referrer-policy"] == "no-referrer"
    assert "camera=()" in r.headers["permissions-policy"]
    assert r.headers["cache-control"] == "no-store"
    assert client.get("/documents").status_code == 200


def test_host_validation_and_method_and_size():
    assert host_allowed("localhost:8000", ["localhost"])
    assert not host_allowed("evil.example", ["localhost"])
    assert host_allowed("anything", ["*"])
    r = client.get("/health", headers={"host": "evil.example"})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "BAD_HOST"
    r = client.request("TRACE", "/health")
    assert r.status_code == 405
    big = client.post(
        "/documents/delete-selected",
        content=b'{"ids": ["' + b"x" * (2 * 1024 * 1024) + b'"]}',
        headers={"content-type": "application/json"},
    )
    assert big.status_code == 413


def test_validation_error_does_not_echo_input():
    payload = "<script>alert(1)</script>"
    r = client.patch(
        "/documents/nope/correct", json={"field": payload, "value": 1, "action": "bogus"}
    )
    assert r.status_code == 422
    assert payload not in r.text


def make_xlsx_zip(entries: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_xlsx_macro_external_and_zipbomb_quarantined():
    base = {"[Content_Types].xml": "<Types/>", "xl/workbook.xml": "<workbook/>"}
    with pytest.raises(QuarantineError, match="MACRO"):
        security_scan("a.xlsx", make_xlsx_zip({**base, "xl/vbaProject.bin": b"MZ"}))
    with pytest.raises(QuarantineError, match="EXTERNAL_LINK"):
        security_scan(
            "a.xlsx", make_xlsx_zip({**base, "xl/externalLinks/externalLink1.xml": "<x/>"})
        )
    with pytest.raises(QuarantineError, match="PATH_TRAVERSAL"):
        security_scan("a.xlsx", make_xlsx_zip({**base, "../evil.xml": "x"}))
    bomb = make_xlsx_zip({**base, "xl/worksheets/sheet1.xml": b"0" * (30 * 1024 * 1024)})
    with pytest.raises(QuarantineError, match="ZIP_BOMB"):
        security_scan("a.xlsx", bomb)


def test_image_bomb_header_quarantined():
    # PNG IHDR claiming 20000x20000 (400 MP) with no real pixel data.
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 20000, 20000, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")
    with pytest.raises(QuarantineError, match="IMAGE_BOMB"):
        security_scan("bomb.png", png)


def test_active_pdf_quarantined_end_to_end():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Invoice Number: INV-1 Total: 10", fontsize=11)
    data = doc.tobytes() + b"\n/JavaScript (app.alert(1))\n"
    doc_id = upload("evil.pdf", data, "application/pdf")
    d = wait_status(doc_id)
    assert d["status"] == "quarantined"
    assert "QUARANTINED" in d["error"]
    assert any(e["event"] == "quarantined" for e in db.audit_events())


def test_csv_formula_injection_escaped():
    assert csv_safe("=2+5") == "'=2+5"
    assert csv_safe("+cmd") == "'+cmd"
    assert csv_safe("@SUM(A1)") == "'@SUM(A1)"
    assert csv_safe("  =2+5").startswith("'")
    assert csv_safe("normal") == "normal"
    assert csv_safe(42) == 42
    doc_id = upload(
        "formula.csv",
        b'Supplier,=HYPERLINK("http://evil")\nTotal,10\n',
        "text/csv",
    )
    wait_status(doc_id)
    r = client.get("/export", params={"format": "csv", "ids": doc_id})
    assert r.status_code == 200
    assert "'=HYPERLINK" in r.text
    assert any(e["event"] == "export" for e in db.audit_events())


def test_xss_payload_stored_and_served_as_text():
    payload = "<script>alert(document.cookie)</script>"
    doc_id = upload(
        "xss.csv",
        f"Supplier,{payload}\nInvoice Number,INV-XSS-1\nTotal,5\n".encode(),
        "text/csv",
    )
    d = wait_status(doc_id)
    assert payload in (d["extracted_text"] or "")  # preserved as data
    r = client.get(f"/documents/{doc_id}/original")
    assert "attachment" in r.headers["content-disposition"]  # CSV never inline
    assert "sandbox" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_traversal_filename_and_original_path():
    doc_id = upload("../../etc/passwd.csv", b"Total,1\n", "text/csv")
    d = wait_status(doc_id)
    assert "/" not in d["filename"] and ".." not in d["filename"]
    r = client.get("/documents/..%2f..%2fetc%2fpasswd/original")
    assert r.status_code in (404, 410)


def test_clear_all_audited_and_secret_scan_clean():
    doc_id = upload("audit.csv", b"Total,1\n", "text/csv")
    wait_status(doc_id)
    r = client.request("DELETE", "/documents", json={"confirm": True})
    assert r.status_code == 200
    events = db.audit_events()
    assert any(e["event"] == "clear_all" for e in events)
    assert all("Total" not in (e["detail"] or "") for e in events)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
    import security_scan

    assert security_scan.scan() == []

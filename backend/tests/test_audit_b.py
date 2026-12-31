"""Audit B fixes: BUG-02/03/05/06/07/10, SEC-02/03, GAP-02, PERF-01/03.

Covers correct() numeric guards, bidirectional cross-verify without
false duplicates, idempotent multi-invoice reprocess, structured
search filters + missing-embedding backfill, dead-letter jobs, batch
upload cap/cleanup, non-ASCII auth, _hits eviction and csv_safe.
"""

import os
import sys
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pymupdf
from app import db, embeddings
from app import main as main_mod
from app.main import app
from app.security import csv_safe
from fastapi.testclient import TestClient

client = TestClient(app)
SFX = uuid.uuid4().hex[:6].upper()
REPO = Path(__file__).resolve().parents[2]


def inv_text(number, total=100, supplier="Seller Ltd", currency="USD", date="2026-01-01"):
    return (
        f"Invoice\nInvoice Number: {number}\nDate: {date}\n"
        f"Supplier: {supplier}\nCustomer: Buyer Ltd\n"
        f"Subtotal: {total - 10:.2f}\nTax: 10.00\nTotal: {total:.2f}\nCurrency: {currency}"
    )


def make_pdf(pages):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    return doc.tobytes()


def csv_invoice(number, total=100, supplier="Seller Ltd", currency="USD", date="2026-01-01"):
    return (
        f"Invoice Number,{number}\nDate,{date}\nSupplier,{supplier}\n"
        f"Customer,Buyer Ltd\nSubtotal,{total - 10:.2f}\nTax,10.00\n"
        f"Total,{total:.2f}\nCurrency,{currency}\n"
    ).encode()


def upload_and_wait(filename, data, mime="application/octet-stream", timeout=60):
    r = client.post("/documents/upload", files=[("files", (filename, data, mime))])
    assert r.status_code == 202, r.text
    doc_id = r.json()["documents"][0]["id"]
    return wait_doc(doc_id, timeout)


def wait_doc(doc_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = client.get(f"/documents/{doc_id}").json()
        if d["status"] in ("completed", "failed", "quarantined"):
            return d
        time.sleep(0.3)
    raise AssertionError("processing timed out")


# BUG-02 ---------------------------------------------------------------------
def test_correct_rejects_bool_nan_infinity_and_rounds_decimal():
    d = upload_and_wait(f"b02-{SFX}.csv", csv_invoice(f"INV-B02-{SFX}"), "text/csv")
    assert d["status"] == "completed"
    for bad in ("NaN", "Infinity", "-Infinity", True):
        r = client.patch(f"/documents/{d['id']}/correct", json={"field": "total", "value": bad})
        assert r.status_code == 400, (bad, r.text)
        assert r.json()["detail"]["code"] == "INVALID_VALUE"
    # Raw non-standard JSON literals a hand-rolled client could send.
    for literal in ("NaN", "Infinity", "-Infinity"):
        r = client.patch(
            f"/documents/{d['id']}/correct",
            content=f'{{"field": "total", "value": {literal}}}',
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 400, (literal, r.text)
    r = client.patch(f"/documents/{d['id']}/correct", json={"field": "custom_flag", "value": True})
    assert r.status_code == 400
    # Decimal ROUND_HALF_UP: 2.675 -> 2.68 (binary float round gives 2.67)
    r = client.patch(f"/documents/{d['id']}/correct", json={"field": "total", "value": 2.675})
    assert r.status_code == 200, r.text
    assert r.json()["result"]["total"] == 2.68


# BUG-03 ---------------------------------------------------------------------
def test_invoice_numbers_dict_rows_and_case_insensitive_lookup(monkeypatch):
    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=()):
            class Cur:
                def fetchall(self):
                    return [{"invoice_number": "INV-PG-1"}, {"invoice_number": "INV-PG-2"}]

            return Cur()

    monkeypatch.setattr(db, "conn", lambda: FakeConn())
    assert db.invoice_numbers() == {"INV-PG-1", "INV-PG-2"}  # no KeyError: 0
    monkeypatch.undo()
    doc_id = db.create_document("case.pdf", 10)
    try:
        db.update_document(
            doc_id, status="completed", result_json='{"invoice_number": "inv-case-' + SFX + '"}'
        )
        found = db.documents_by_invoice(f" INV-CASE-{SFX} ")
        assert [d["id"] for d in found] == [doc_id]
    finally:
        db.delete_document(doc_id)


def test_compose_worker_nginx_dockerfile_static():
    compose = (REPO / "docker-compose.yml").read_text()
    worker = compose.split("  worker:")[1]
    assert "docintel-data:/data" in worker
    assert 'UPLOAD_DIR: "/data/uploads"' in worker
    assert 'DISABLE_WORKERS: "1"' in worker
    assert "ARTICUL8_API_KEY" in worker
    assert compose.count("condition: service_healthy") >= 3
    assert compose.count("healthcheck:") >= 4
    nginx = (REPO / "frontend/nginx.conf").read_text()
    for needle in (
        "client_max_body_size 250m",
        "proxy_request_buffering off",
        "proxy_buffering off",
        "proxy_read_timeout 600s",
        "proxy_send_timeout 600s",
        "X-Content-Type-Options",
        "X-Frame-Options",
        "Content-Security-Policy",
    ):
        assert needle in nginx, needle
    assert "MALLOC_ARENA_MAX=2" in (REPO / "Dockerfile.backend").read_text()
    assert app.version in (REPO / "CHANGELOG.md").read_text()


# BUG-05 + BUG-07 --------------------------------------------------------------
def test_cross_verify_bidirectional_no_false_duplicate_provenance():
    number = f"INV-B07-{SFX}"
    first = upload_and_wait(f"b07a-{SFX}.csv", csv_invoice(number.lower(), 100), "text/csv")
    assert first["status"] == "completed"
    # Matching PDF (different case) reconciles: no DUPLICATE, no mismatch.
    pdf = upload_and_wait(f"b07-{SFX}.pdf", make_pdf([inv_text(number, 100)]), "application/pdf")
    codes = [e["code"] for e in pdf["errors"]]
    assert "DUPLICATE_INVOICE" not in codes, pdf["errors"]
    assert "CROSS_VERIFY_MISMATCH" not in codes, pdf["errors"]

    # Mismatching pair: BOTH documents flagged, with provenance.
    number2 = f"INV-B07M-{SFX}"
    excel = upload_and_wait(f"b07m-{SFX}.csv", csv_invoice(number2, 100), "text/csv")
    assert not any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in excel["errors"])
    pdf2 = upload_and_wait(f"b07m-{SFX}.pdf", make_pdf([inv_text(number2, 200)]), "application/pdf")
    for doc, other_id in ((pdf2, excel["id"]), (db.get_document(excel["id"]), pdf2["id"])):
        mismatches = [e for e in doc["errors"] if e["code"] == "CROSS_VERIFY_MISMATCH"]
        assert mismatches, doc["errors"]
        assert all(e["other_doc_id"] == other_id for e in mismatches)
        assert all(e["pair_type"] == "pdf_spreadsheet" for e in mismatches)
        assert doc["manual_review"] is True
        assert not any(e["code"] == "DUPLICATE_INVOICE" for e in doc["errors"])


def test_correct_preserves_cross_verify_and_meta_flags():
    number = f"INV-B05-{SFX}"
    upload_and_wait(f"b05-{SFX}.csv", csv_invoice(number, 100), "text/csv")
    pdf = upload_and_wait(f"b05-{SFX}.pdf", make_pdf([inv_text(number, 300)]), "application/pdf")
    assert any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in pdf["errors"])
    db.update_document(
        pdf["id"],
        processing_meta='{"frames_truncated": true, "failed_pages": [3]}',
    )
    r = client.patch(
        f"/documents/{pdf['id']}/correct", json={"field": "reviewer_note", "value": "checked"}
    )
    assert r.status_code == 200, r.text
    codes = [e["code"] for e in r.json()["errors"]]
    assert "CROSS_VERIFY_MISMATCH" in codes
    assert "FRAMES_TRUNCATED" in codes
    assert "PAGES_FAILED" in codes
    assert r.json()["manual_review"] is True
    # Correcting the total to match clears BOTH sides; changing the
    # invoice number away also clears the old counterpart.
    csv_id = db.documents_by_invoice(number, exclude_id=pdf["id"])[0]["id"]
    client.patch(f"/documents/{pdf['id']}/correct", json={"field": "subtotal", "value": 90})
    r = client.patch(f"/documents/{pdf['id']}/correct", json={"field": "total", "value": 100})
    assert not any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in r.json()["errors"])
    assert not any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in db.get_document(csv_id)["errors"])
    client.patch(f"/documents/{pdf['id']}/correct", json={"field": "total", "value": 300})
    assert any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in db.get_document(csv_id)["errors"])
    client.patch(
        f"/documents/{pdf['id']}/correct",
        json={"field": "invoice_number", "value": f"INV-B05-NEW-{SFX}"},
    )
    assert not any(e["code"] == "CROSS_VERIFY_MISMATCH" for e in db.get_document(csv_id)["errors"])


# BUG-06 ---------------------------------------------------------------------
def test_reprocess_multi_invoice_idempotent_child_redirect_fresh(monkeypatch):
    pages = [inv_text(f"INV-B06-{SFX}-{i}", 100 * i) for i in (1, 2, 3)]
    d = upload_and_wait(f"b06-{SFX}.pdf", make_pdf(pages), "application/pdf")
    assert d["part_total"] == 3
    before = [p["id"] for p in db.siblings(d["id"])]
    assert len(before) == 3

    r = client.post(f"/documents/{d['id']}/reprocess")
    assert r.status_code == 202
    wait_doc(d["id"])
    after = [p["id"] for p in db.siblings(d["id"])]
    assert after == before  # same rows reused, no duplicate siblings

    child_id = before[1]
    r = client.post(f"/documents/{child_id}/reprocess")
    assert r.status_code == 202
    assert r.json()["id"] == d["id"] and r.json()["redirected_from"] == child_id
    wait_doc(d["id"])
    assert [p["id"] for p in db.siblings(d["id"])] == before

    # ?fresh=true clears the page cache (enqueue stubbed to observe state)
    db.save_page_text(d["id"], 1, "stale cached text")
    monkeypatch.setattr(main_mod, "enqueue", lambda doc_id: None)
    r = client.post(f"/documents/{d['id']}/reprocess", params={"fresh": True})
    assert r.status_code == 202 and r.json()["fresh"] is True
    assert db.cached_pages(d["id"]) == {}
    monkeypatch.undo()
    main_mod.enqueue(d["id"])
    wait_doc(d["id"])


# SEC-02 ---------------------------------------------------------------------
def test_non_ascii_api_key_is_401_not_500(monkeypatch):
    monkeypatch.setattr(main_mod, "AUTH_ENABLED", True)
    monkeypatch.setattr(main_mod, "AUTH_API_KEY", "correct-key")
    r = client.get("/documents", headers={b"x-api-key": "টেস্ট-কী".encode()})
    assert r.status_code == 401, r.text
    assert any(e["event"] == "auth_failed" for e in db.audit_events(20))
    r = client.get("/documents", headers={"x-api-key": "correct-key"})
    assert r.status_code == 200


def test_batch_upload_cap_cleans_up(monkeypatch):
    monkeypatch.setattr(main_mod, "MAX_BATCH_UPLOAD_BYTES", 64)
    before_total = db.count_documents()
    before_files = set(os.listdir(main_mod.UPLOAD_DIR))
    data = csv_invoice(f"INV-BATCH-{SFX}", 100)
    assert len(data) > 64
    r = client.post("/documents/upload", files=[("files", (f"batch-{SFX}.csv", data, "text/csv"))])
    assert r.status_code == 413, r.text
    assert r.json()["detail"]["code"] == "BATCH_TOO_LARGE"
    assert db.count_documents() == before_total  # no orphan row
    assert set(os.listdir(main_mod.UPLOAD_DIR)) == before_files  # no partial file


# GAP-02 ---------------------------------------------------------------------
def test_structured_search_filters():
    a = upload_and_wait(
        f"s1-{SFX}.csv",
        csv_invoice(
            f"INV-S1-{SFX}", 500, supplier=f"Dhaka {SFX} Traders", currency="BDT", date="2026-02-01"
        ),
        "text/csv",
    )
    upload_and_wait(
        f"s2-{SFX}.csv",
        csv_invoice(
            f"INV-S2-{SFX}", 50, supplier=f"Other {SFX} Co", currency="USD", date="2026-03-01"
        ),
        "text/csv",
    )
    r = client.get("/search", params={"currency": "bdt", "min_total": 100})
    assert r.status_code == 200, r.text
    ids = [x["document"]["id"] for x in r.json()["results"]]
    assert a["id"] in ids
    assert all(
        (x["document"]["result"] or {}).get("currency") == "BDT" for x in r.json()["results"]
    )
    r = client.get("/search", params={"supplier": f"dhaka {SFX.lower()}"})
    assert [x["document"]["id"] for x in r.json()["results"]] == [a["id"]]
    r = client.get("/search", params={"invoice_number": f"inv-s1-{SFX.lower()}"})
    assert [x["document"]["id"] for x in r.json()["results"]] == [a["id"]]
    r = client.get(
        "/search",
        params={
            "q": "Traders",
            "date_from": "2026-01-15",
            "date_to": "2026-02-15",
            "max_total": 600,
        },
    )
    assert a["id"] in [x["document"]["id"] for x in r.json()["results"]]
    assert client.get("/search", params={"date_from": "01/02/2026"}).status_code == 400
    assert client.get("/search", params={"min_total": 10, "max_total": 5}).status_code == 400


def test_semantic_search_backfills_missing_embedding():
    def fake(texts):
        return [[1.0, 0.0] if "zebra" in t.lower() else [0.0, 1.0] for t in texts]

    embeddings.set_embedder(fake)
    try:
        d = upload_and_wait(
            f"zebra-{SFX}.csv",
            csv_invoice(f"INV-ZB-{SFX}", 10, supplier=f"Zebra {SFX} Supplies"),
            "text/csv",
        )
        # Simulate a pre-embedding document.
        db.update_document(d["id"], embedding_json=None, _record_history=False)
        assert db.get_document(d["id"])["has_embedding"] is False
        r = client.get("/search", params={"q": "zebra", "mode": "semantic"})
        assert r.status_code == 200, r.text
        assert r.json()["mode"] == "semantic_embeddings"
        assert d["id"] in [x["document"]["id"] for x in r.json()["results"]]
        assert db.get_document(d["id"])["has_embedding"] is True  # backfilled
    finally:
        embeddings.set_embedder(None)


# BUG-10 ---------------------------------------------------------------------
def test_recover_jobs_dead_letters_after_max_attempts():
    with db._lock:
        doc_id = db.create_document("poison.pdf", 10)
        job_id = db.enqueue_job(doc_id)
        with db.conn() as c:
            c.execute(
                "UPDATE jobs SET status='processing', attempts=? WHERE id=?",
                (db.MAX_JOB_ATTEMPTS, job_id),
            )
        db.recover_jobs()
        with db.conn() as c:
            job = dict(c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
        assert job["status"] == "failed" and "dead-letter" in job["error"]
        assert db.get_document(doc_id)["status"] == "failed"
        assert db.claim_job("test", document_id=doc_id) is None
        db.delete_document(doc_id)


# SEC-03 / PERF-03 -------------------------------------------------------------
def test_csv_safe_whitespace_and_newline_bypass():
    assert csv_safe(" -cmd").startswith("'")
    assert csv_safe("\n=cmd").startswith("'")
    assert csv_safe("\t-cmd").startswith("'")
    assert csv_safe("normal") == "normal"
    assert csv_safe(42) == 42


def test_hits_eviction():
    stale = time.time() - 3600
    for i in range(5000):
        main_mod._hits[f"10.0.{i // 256}.{i % 256}"] = deque([stale])
    try:
        assert client.get("/stats").status_code == 200
        assert not any(k.startswith("10.0.") for k in main_mod._hits)
    finally:
        for k in [k for k in main_mod._hits if k.startswith("10.0.")]:
            del main_mod._hits[k]


def test_keyset_iter_documents_no_duplicates():
    ids = [d["id"] for d in db.iter_documents(page=7)]
    assert len(ids) == len(set(ids))
    assert len(ids) == db.count_documents()

"""Lightweight mode: lazy OCR engine, summary list payload, mode presets."""

import os

os.environ.setdefault("DATABASE_PATH", "/tmp/test_lightweight.db")

from app import db, processing  # noqa: E402
from app.main import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app)


def test_health_does_not_load_ocr_engine():
    processing._rapidocr_engine = None
    processing._rapidocr_failed = False
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["performance_mode"] in ("light", "balanced", "max")
    assert body["ocr_concurrency"] >= 1
    assert body["ocr_engine_loaded"] is False  # lazy: idle stays light
    assert processing._rapidocr_engine is None


def test_list_summary_omits_extracted_text():
    db.init_db()
    doc_id = db.create_document("light-summary.csv", 10)
    db.update_document(
        doc_id,
        status="completed",
        extracted_text="x" * 5000,
        result_json='{"invoice_number": "INV-LIGHT-1", "total": 5}',
    )
    rows = db.list_documents(limit=5, summary=True)
    row = next(r for r in rows if r["id"] == doc_id)
    assert "extracted_text" not in row
    assert row["result"]["invoice_number"] == "INV-LIGHT-1"
    full = db.get_document(doc_id)
    assert full["extracted_text"] == "x" * 5000
    r = client.get("/documents?limit=5")
    assert all("extracted_text" not in d for d in r.json()["documents"])


def test_presets_are_light_by_default():
    assert processing.PRESET["ocr_concurrency"] == 2  # balanced: page-wise parallel, still bounded
    assert processing._PRESETS["light"]["ocr_concurrency"] == 1
    assert processing.PRESET["bangla_passes"] == 2
    assert processing.PRESET["ocr_max_px"] <= 2000

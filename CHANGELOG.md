# Changelog

## 1.4.0 — Easy setup mode (2026-12-30)
- One run after clone installs and starts everything: Windows
  double-click `START.bat`, Linux/Mac `./start.sh`, shared stdlib-only
  `run.py` launcher. Finds Python 3.12 exactly (re-execs under it,
  clear install help when missing), creates `.venv`, pip + npm installs
  skipped when already present (fast re-runs), `npm.cmd` on Windows to
  avoid PowerShell execution-policy blocks, optional Tesseract/Bangla
  check with guidance, port-in-use messages, health wait, browser
  auto-open, Ctrl+C stops both. Flags: --setup-only/--no-browser/
  --backend-only/--frontend-only.

## 1.3.0 — Bangla OCR, more fields, 2000-file batches, review popup (2026-12-30)
- Bangla: label synonyms + digit conversion + টাকা->BDT in extraction;
  optional Tesseract `ben+eng` OCR pass when English OCR is weak
  (auto-detected, graceful when absent). Synthetic Bangla scan evaluation
  in `evaluation/bangla_ocr_report.json`.
- Fields: due_date, po_number, payment_terms, discount, shipping_charge,
  amount_paid, balance_due, supplier/customer address, supplier phone/
  email, tax_id, plus bounded `extra_fields`. Validation math accounts
  discount/shipping and balance. Seller/Buyer/Tax Amount labels and
  US MM/DD/YYYY (unambiguous cases) fixed from dataset findings.
- Batch/speed: MAX_FILES_PER_UPLOAD 50 -> 2000, uploads stream to disk,
  bounded parallel worker pool (WORKER_CONCURRENCY), fast formats first,
  OCR fast-path accept (score + core fields), large-image downscale,
  SQLite WAL. Mixed 100-file benchmark on dev host: 17.4 -> 43.9 docs/min.
- Export: ALL documents (every status) in one streamed CSV/JSON with all
  fields, line items, extra fields and full extracted_text; UTF-8 BOM.
- Manual-review popup: original document preview beside highlighted
  problem sections, in-place correction, auto-clear on resolve, next-item
  navigation, Esc/ARIA. Original-file endpoint (inline, traversal-safe).

## 1.2.0 — Advisory AI + free local LLM (2026-12-30)
- Articul8 Bivia advisory decision layer (choice API only, not a general
  LLM): routing second opinion, document-type classification, advisory-only
  total-candidate suggestion. Rules authoritative — AI disagreement /
  abstain / low probability only raises manual review. Compact feature
  summaries only (no raw text/names/amounts), 5 s timeout, no retries,
  circuit breaker, env key, disabled by default. Persisted in DB + history,
  UI panel, `/stats` AI–rules agreement rate, export columns.
- Live synthetic Bivia check: 6/6 sensible decisions (clean AUTO_APPROVE
  p=0.992; mismatch/missing/duplicate MANUAL_REVIEW; receipt RECEIPT;
  candidate pick matches extracted total)
  (`evaluation/articul8_decision_report.json`).
- Free local LLM fallback (Ollama `qwen2.5:1.5b`, CPU, no paid API/key):
  fills missing/low-confidence fields (free-form invoices) under grounding
  guardrails — values must literally appear in source text, never
  overwrites rule values, conflict -> manual review, `source="llm_local"`.
  Optional, off by default, graceful when unavailable. Live-verified on a
  synthetic free-form set: 35.42% -> 95.83% field accuracy
  (`evaluation/llm_fallback_report.json`).
- DB: `ai_decision_json` column + migration. Frontend: advisory AI panel,
  AI agreement stats card. Tests: 40 -> 55 passing (mocked AI/LLM).

## 1.1.0 — Professional hardening pass (2026-12-30)
- Multi-pass OCR (OpenCV preprocessing: CLAHE/sharpen, deskew, adaptive
  threshold, denoise, rotations, inversion) with per-pass quality scoring;
  chosen pass recorded in metadata.
- Degraded-scan evaluation set (13 variants): 13/13 extract all 9 checked
  fields correctly (`evaluation/ocr_robustness_report.json`).
- Extraction robustness: label synonyms, ISO date normalisation, currency
  symbols (৳/$/€/£), thousand separators, OCR digit confusions, glued-name
  splitting, OCR-mangled line-item separators.
- API/security: upload size/count limits, extension + magic-byte validation,
  filename sanitisation, optional API-key auth, CORS allow-list, rate limit,
  security headers, structured errors, pagination/filtering, stats, export
  JSON/CSV, correction audit history, health/readiness, OpenAPI tags.
- DB: invoice_number column + indexes (status/created/invoice/manual_review),
  in-place migration, processing-history usage verified.
- Large-PDF benchmark: 1000-page digital PDF in 0.11 s
  (`evaluation/large_pdf_report.json`); multi-file batch test.
- Frontend dashboard: stats cards, status/review filters, badges, confidence
  + source per field, validation/cross-verify view, correction, history,
  export, drag-and-drop upload, loading/empty/error states, responsive,
  accessibility basics.
- Packaging: pinned dependencies, `.env.example`, ruff lint/format (clean),
  Docker + compose and GitHub CI workflow (both untested on dev host,
  YAML-validated), sample pack incl. degraded scans, full docs.
- Tests: 16 → 40 passing.

## 1.0.1 — Working OCR (2026-12-30)
- RapidOCR (pip-only ONNX) wired in with Tesseract fallback; clean scan and
  scanned-PDF extraction verified end-to-end; 16 tests passing.

## 1.0.0 — MVP (2026-12-30)
- FastAPI + SQLite + React: Tasks 1–7, 14 tests, synthetic evaluation
  (20 invoices, 99.37% field accuracy), README/architecture/AI disclosure.

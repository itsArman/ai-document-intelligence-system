# Changelog

## 2.2.4 — 2027-01-01
- Launcher and UI messages are English-only (console output, START.bat,
  start.sh, field placeholder); Bangla remains a supported document
  language for OCR/extraction.

## 2.2.3 — 2026-12-31
- Formatted Excel (.xlsx) export for all/selected (styled frozen header,
  auto-filter, column widths, fixed row height, typed numbers/dates,
  status/manual-review highlighting); dashboard Export Excel is primary.
- Export columns reordered core-invoice-first, metadata later, wide text
  last; CSV `extracted_text` newlines flattened to ` | ` (JSON/XLSX keep
  full text).

## 2.2.2 — 2026-12-31
- Final-audit polish: API version synced (2.2.2), Bangla OCR evaluation
  re-run after sample tofu fix, traineddata downloads pinned by SHA-256.

## 2.2.1 — 2026-12-31
- Re-audit fixes: false DUPLICATE_INVOICE on invoice-number correction,
  post-%%EOF tail scan for >64 KB PDFs, nginx CSP scoped to static app
  (Swagger /api/docs), 3-decimal unit_price preserved, RQ mode disables
  DB workers, export 401 prompt+retry, Bangla sample Latin-font runs,
  .xls macro markers narrowed.
- CSV delimiter: pipe line-item rows no longer hijack comma CSVs
  (evaluation back to 99.37% with P95 0.012 s, re-run recorded).


## 2.2.0 — Master-audit fixes (2026-12-31)
- Frontend: manual-review modal now refreshes from the saved record
  (no stale fields); non-numeric corrections are rejected in the UI
  instead of becoming `null`; documents with failed pages
  (`PAGES_FAILED`) get a Reprocess button; TIFF originals are offered
  as a download instead of a broken inline image; polling no longer
  overwrites search results; detail/history replies for a previously
  selected document are dropped; a wrong API key prompts once and
  retries once (no prompt loop).
- Search UI: actual mode badge (keyword / semantic-embeddings /
  semantic-TF-IDF-fallback), per-result score column, and structured
  filter inputs (currency, min/max total, invoice-date range) wired
  to the `/search` parameters.
- Backend hardening from the same audit (extraction/validation,
  queue/reprocess idempotency, cross-verification, upload/auth
  guards, deployment config) landed alongside this entry; see the
  code and tests for the per-area detail.
- Docs honesty: README latency figures synced exactly to the
  `evaluation/*.json` reports (clean-set 0.192 s/document average;
  LLM average 11.525 s/document incl. first-call model load; P95 not
  derivable from the stored report and not claimed —
  `run_evaluation.py` now emits per-document seconds + P95);
  architecture ERD gains `content_hash` and the measured (not
  extrapolated) 1000-page scanned run; SECURITY production checklist
  extended (proxy body-size/headers, batch caps, LLM untrusted-input
  handling, secrets, backup/restore).

## 2.1.1 — Compose/container security (2026-12-31)
- Compose: backend/frontend bind 127.0.0.1 only; PostgreSQL/Redis
  publish no host ports; scale profile requires POSTGRES_PASSWORD
  from the environment (weak default removed).
- Containers run non-root (backend appuser, unprivileged nginx:8080).
- Pillow CVE-2026-137940 documented (ImageMath unused; CI ignore with
  justification until a fixed release is installable).
- Bandit B608/B310 warnings verified one by one; nosec with reasons,
  Ollama URL scheme validated.

## 2.1.0 — Re-review follow-ups (2026-12-31)
- Semantic embeddings by default: easy setup installs fastembed
  (`SKIP_EMBEDDINGS=1` opts out), model downloads lazily on first
  semantic search, status in `/health`; TF-IDF fallback stays labelled.
  Verified end-to-end: synonym query "automobile repair bill" ranks the
  car-service invoice first (0.7234) where keyword search finds nothing.
- README honesty: Docker/PostgreSQL/Redis-RQ marked not live-tested
  (unit/compose only); label-less invoices plainly require the local
  LLM active, otherwise nulls + manual review by design.
- Realistic mobile-photo evaluation: 5 synthetic cases (perspective,
  shadow, glare, crumple, low-light) — 35/35 fields
  (`evaluation/realistic_report.json`; images not committed).
- Large scanned PDF: page rendering now streams into the OCR pool with
  a bounded number in flight (render-all-first peaked >2.5 GB RSS and
  OOM-killed at page 30/1000 on a shared host).
- Walkthrough video recorded from the real dashboard (see
  `WALKTHROUGH.md`); updated CV + portfolio pack prepared.
- Real 1000-page compressed scanned-PDF benchmark measured (not
  extrapolated): 97 MB at ~95 KB/page, 1000 records, 0 failed pages,
  invoice number + total exact 1000/1000, 81 min on a shared loaded
  4-vCPU host (`evaluation/scanned_pdf_report.json`).

## 2.0.0 — External-review fixes + upgrades (2026-12-30)
Reproduced first, then fixed (each with tests):
- Multi-invoice files: 3-invoice PDF previously yielded 1 record, rest
  silently lost. Now split per invoice (page/section boundaries,
  part_index/part_total, shared source); multi-page single invoice
  does not split; possible-multi flag when evidence is weak.
- Register CSV/XLSX: header row was extracted as data
  (invoice_number="Date"). Register sheets now yield one record per
  row (EN+BN column mapping, header never data, empty cells null);
  PDF-Excel cross-check works per row.
- Multi-page TIFF: all frames OCR'd with page markers (was first
  frame only); frame cap flags manual review instead of dropping.
- LLM main pipeline: local Ollama structured extraction auto-detected
  (LLM_MODE=auto), launcher offers model pull, grounding verification
  unchanged, honest rules-only status in /health + dashboard.
  Live re-run: rules 35.42% -> rules+LLM 95.83% (synthetic free-form).
- Large scanned PDF: page-wise parallel OCR (balanced 2, ONNX threads
  capped), persisted progress + failed-page list, per-page cache
  resume/retry, upload limit 25MB -> 200MB. 20-page scanned benchmark:
  46.9s serial -> 37.2s parallel (1.26x); 1000-page ~31min labelled
  extrapolation.
Upgrades (optional profiles; default stays zero-hassle, no key):
- Persistent DB job queue (survives restart, recovery on startup);
  Redis/RQ optional profile. PostgreSQL via DATABASE_URL; optional
  AUTH_ENABLED API key (default OFF). Real embeddings via optional
  fastembed (verified 384-dim) with TF-IDF fallback labelled honestly.
- Expanded per-category evaluation (layouts/scanned/line-items/
  register/multi-invoice 100% on synthetic labelled cases; label-less
  rules-only 37.5%). Seller/Buyer label-vs-name extraction bug fixed.
- PROGRESS.md removed from repo (personal notes); README/SECURITY/
  architecture/AI-disclosure contradictions fixed (test count, auth,
  LLM, limits, search, TIFF).

## 1.9.1 — CI audit fix: vite 7 (2026-12-30)
- GitHub CI frontend job failed `npm audit --audit-level=high`:
  esbuild <=0.24.2 / vite <=6.4.5 (GHSA-67mh-4wv8-2f99). Upgraded
  vite ^5.4.0 -> ^7.3.8 and @vitejs/plugin-react ^4.3.1 -> ^5.2.0;
  lockfile now resolves esbuild 0.28.2. Build and dev server verified
  locally; npm audit endpoint is policy-blocked on the dev host, so
  the clean audit itself is verified by CI.

## 1.9.0 — Lightweight performance modes (2026-12-30)
- Profiling (20-image batch, this host): idle RSS after /health 165 MB,
  startup 1.29 s, peak RSS 1,433 MB, 18.3 docs/min. Cause: /health
  loaded the OCR engine, 4 workers ran OCR concurrently (ONNX +
  OpenCV variants + Tesseract subprocesses), list polling carried
  full extracted_text.
- `PERFORMANCE_MODE=light|balanced|max`, default balanced: 3 workers
  but OCR serialised to 1 at a time (ONNX intra-op threads capped at
  2), lazy OCR engine load, 2000px OCR cap, 2 Bangla Tesseract
  passes, rotation variants before expensive denoise, variant
  upscale capped by max dimension, summary list rows, 5 s polling.
- After: idle 52 MB, startup ~0.6-1.1 s, peak ~780 MB,
  33.5 docs/min on the same 20 images. Degraded robustness still
  13/13; Bangla recharge merged text unchanged.

## 1.8.0 — Line-item names actually extracted (2026-12-30)
- Root cause: the parser only knew pipe rows and `qty x price = amount`
  with 2-decimal prices and Latin-only names. The common
  `name x qty @ price = amount` layout (the whole 2000-document
  dataset), plain table rows, whole-number prices, serial numbers and
  Bangla item names were all missed — item names almost never appeared.
- Now parsed: pipe/OCR-separator rows, `x qty @ price = amount`,
  `qty x price = amount`, plain space/tab table rows (serial, currency,
  thousand separators), rows under a detected English/Bangla table
  header (header fixes qty/price/amount columns; name+qty+amount and
  name+amount rows accepted inside the block), Bangla names/digits.
  Block stops at subtotal/total/tax/discount/shipping summary lines;
  a lone qty of 1 is no longer mistaken for an OCR pipe; label/date
  lines never become items. Missing qty/price stay null.
- Spreadsheet pipeline: item-table header rows (Description/Quantity/
  Unit Price/Amount, পণ্যের নাম/পরিমাণ/দর/মোট) keep their column
  meaning and emit canonical item rows instead of flattened
  "Name: qty" label lines; item rows no longer duplicate as dynamic
  extra fields.
- Export gains a readable `item_names` column ("Mouse H; Desk Lamp W")
  alongside the full `line_items` JSON; detail table already showed
  names once extracted. Validation sum/math checks unchanged.
- Measured on a stratified clean sample of the 2000-document dataset
  (66 docs, 158 ground-truth items, exact name match): **2.5% -> 77.8%**
  of item names; xlsx/pdf_digital/csv/xls **100%**, OCR formats
  partial (jpg 43.8%, png 76.9%, tiff 50.0%, pdf_scan 46.2% — degraded
  scans misread/glue names, e.g. "WidgetQ", "Cleaning Kit 1").
- Tests 91 -> 100 passing; frontend build passes; ruff clean.

## 1.7.0 — Top-level security guard, zero access key (2026-12-30)
- **All access-key/auth machinery removed**: reviewers clone -> START ->
  dashboard works with zero credentials. No key is generated, required,
  or configurable for project access. (`ARTICUL8_API_KEY` remains only as
  the optional external advisory service's own env key; it gates nothing.)
- Upload quarantine (`status=quarantined`, never processed): xlsx zip-bomb
  ratios/entry caps, macro/external-link/embedded-object detection, xls
  macro markers, active-PDF (JavaScript/launch/embedded files) + page/
  object caps, image pixel/frame bombs, binary/script CSV, spreadsheet
  sheet/row/column caps, SHA-256 duplicate-content flag.
- Request guard: host validation, method allow-list, body-size caps,
  per-IP rate limit, timeout, strict CSP/security headers, no-store on
  document data, HSTS on HTTPS, CORS allow-list without credentials.
- CSV formula-injection escaping on export; original spreadsheets served
  as attachments under CSP sandbox; validation errors don't echo input;
  audit log for clear-all/delete/export/quarantine/rate-limit; log secret
  redaction; repo secret scan + pip-audit/npm-audit in CI.
- `SECURITY.md`: threat model, guards, deployment checklist (auth/TLS
  must be added before real deployment — none built in, by design).
- Tests 81 -> 91 passing.

## 1.6.0 — Bangla/English OCR merge, dynamic fields, clear-all (2026-12-30)
- Bangla/mixed screenshots no longer come out as garbage: RapidOCR and
  Tesseract ben+eng (original psm6/psm4 + grayscale-upscale variants for
  coloured UI headers) are merged by bounding-box position — Bangla in
  its place, English/numbers in theirs, reading order preserved, no
  duplicated lines. Scoring credits Bangla script and penalises CJK
  garbage tokens. Clean English invoices keep the fast path.
- Receipt/recharge extraction: পরিমাণ/খরচ/চার্জ/ট্রানজেকশন আইডি/সময়/
  প্রাপক labels, Bangla month dates, ৳ misreads (t/$/৮/চ) -> BDT.
  Synthetic recharge screenshot sample (`samples/sample-bangla-recharge.png`)
  extracts total 160, date 2026-11-16, transaction 76BQY54T.
- Dynamic fields: every label/value pair a document has becomes a field
  (unknown/Bangla labels preserved); detail shows present fields +
  missing required; add/remove custom fields in detail/review via the
  correction API (audit-logged); CSV export columns = union of fields
  present (blank where absent, extracted_text last); search covers
  dynamic values.
- Clear all records (type-CLEAR confirm, count shown) + Delete selected:
  documents, history and originals removed; workers never recreate
  deleted documents. Backend DELETE /documents (confirm required) and
  POST /documents/delete-selected.

## 1.5.0 — Selection export + Bangla OCR auto-setup (2026-12-30)
- Selection export: tick rows (or select-all-on-page) and export only the
  selected documents to CSV/JSON (`GET /export?ids=id1,id2`, max 5000 ids,
  unknown ids ignored, empty/over-cap = 400). Selection survives
  pagination/polling; Export all unchanged. Same columns incl.
  extracted_text + UTF-8 BOM.
- Bangla OCR auto-setup in the launcher: on Windows, START.bat installs
  Tesseract via winget when missing (silent; one UAC prompt possible —
  the package installs to Program Files, ships only eng+osd, no PATH),
  then downloads ben+eng traineddata from the official tessdata repo
  into project-local `tessdata/` (no admin) and passes
  TESSERACT_CMD/TESSDATA_PREFIX to the backend, which also auto-detects
  `tessdata/` itself. Any failure prints exact manual steps and startup
  continues. Opt out: SKIP_BANGLA_OCR_INSTALL=1. Dashboard header and
  /health now show the Bangla OCR reason (ready / ben data missing /
  Tesseract not installed).

## 1.4.1 — Dashboard detail panel fix (2026-12-30)
- Detail/correction panel no longer disappears during batch processing:
  it is keyed by document ID (fetched via GET /documents/{id}) instead of
  being looked up in the latest-50 list page, and now sits above the
  table with scroll-into-view on row click and a Close button.
- List pagination: "Showing X of Y" + Load more (50/page); polling merges
  the refreshed first page with already-loaded older rows, and typed
  corrections are never reset by polling.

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
  filename sanitisation, CORS allow-list, rate limit,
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

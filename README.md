# AI-Powered Document Intelligence System

Senior AI Engineer assessment project. Upload invoices (PDF/JPG/PNG/TIFF/XLSX/
XLS/CSV) — clean, skewed, rotated, blurred, noisy or faded scans — extract
structured fields, validate, cross-verify, search, correct and export, with
honest uncertainty handling: **missing fields are `null`, never invented;
uncertain records are flagged `MANUAL_REVIEW_REQUIRED`.**

## Measured results (synthetic data, real measurements — see `evaluation/`)
- **Tests:** 55 pytest tests passing (processing, OCR incl. degraded scans,
  spreadsheet, extraction, validation, API, security, failure scenarios,
  Articul8 advisory layer + local-LLM guardrails, all mocked).
- **Extraction evaluation:** 20 labelled synthetic invoices, 20/20 success,
  **99.37% field accuracy**, ~0.03 s/document average
  (`evaluation/evaluation_report.json`).
- **Degraded-scan OCR:** 13/13 variants (clean, skew 3°/7°/−5°, rotated
  90°/180°, blurred, noisy, low-contrast, dark, JPEG q30, low-res,
  blur+skew+low-contrast) extract **all 9 checked fields correctly**
  (`evaluation/ocr_robustness_report.json`, per-variant detail included).
- **Large PDF:** 1000-page digital PDF processed page-by-page in **0.11 s**
  (~8,800 pages/s, peak RSS ~58 MB) (`evaluation/large_pdf_report.json`).
- **Free local LLM fallback (live, synthetic free-form set):** rules-only
  field accuracy **35.42%** → rules + Ollama `qwen2.5:1.5b` **95.83%**
  (6 paragraph/email-style invoices, 8 fields each); ~7.6–9.3 s/document
  on this loaded 4-CPU/no-GPU host after a 38 s first-call model load
  (`evaluation/llm_fallback_report.json`, failures included).
- **Articul8 Bivia advisory decisions (live, synthetic):** 6/6 scenarios
  decided sensibly — clean invoice AUTO_APPROVE (p=0.992), total mismatch /
  missing fields / duplicate MANUAL_REVIEW (p=0.973–0.990), receipt-like
  document RECEIPT (p=0.965), ambiguous-total candidate pick matching the
  extracted total (p=0.996); API latency ~51–55 ms (1.86 s for the
  candidate question) (`evaluation/articul8_decision_report.json`).

All datasets are synthetic and labelled as such; no real invoices were
available. Accuracy on real-world scans (handwriting, severe damage) is not
claimed — see Known limitations.

## Stack & design decisions
Alternatives to the suggested technologies are explicitly allowed by the
brief; full rationale table in `docs_architecture.md`.
- **Backend:** Python FastAPI + SQLite (PostgreSQL-ready schema, indexed).
  FastAPI chosen for the Python OCR/spreadsheet ecosystem in one process.
- **Frontend:** React + Vite dashboard (stats, filters, status badges,
  confidence/source per field, correction, history, export, responsive,
  keyboard/ARIA basics).
- **PDF:** PyMuPDF page-by-page; pages with <20 chars of digital text are
  treated as scanned and sent to OCR. Encrypted PDFs fail with a clear error.
- **OCR (multi-pass):** RapidOCR (`rapidocr-onnxruntime`, pip-only — ONNX
  models bundled, no system binary/apt needed) + OpenCV preprocessing,
  Tesseract binary as fallback. Original → CLAHE/sharpen-enhanced → (only if
  still weak) deskew, adaptive threshold, denoise, 90/180/270 rotations,
  inversion. Each pass is scored; the best wins and the chosen pass is stored
  in metadata. `GET /health` reports the engine that will actually run.
- **Spreadsheets:** pandas/openpyxl (+xlrd for .xls), all sheets,
  label:value rows normalised so the same extraction rules apply to PDF,
  Excel and CSV (enables PDF↔Excel cross-verification).
- **Extraction:** rule/regex-first with label synonyms (Bill No, Amount
  Payable, VAT, Vendor, Billed To…), date formats normalised to ISO
  (`15/12/2026`, `20 Dec 2026`, …), currency symbols (৳/Tk→BDT, $→USD, €, £),
  thousand separators, OCR digit-confusion tolerance, per-field
  `confidence` + `source`. Optional LLM fallback (local Ollama) exists but is
  **disabled by default; no API key was used** (mocked unit test covers it).
- **Validation:** missing fields, invalid numerics, duplicate invoice
  numbers, subtotal+tax vs total, line-item sums and per-item math, plus
  PDF-PDF / PDF-Excel cross-verification by invoice number.
- **Background jobs:** FastAPI BackgroundTasks + DB job status + UI polling.
  Scale-up: Redis/BullMQ or Celery (documented).
- **Search:** keyword + semantic via TF-IDF cosine similarity.
  Scale-up: vector DB (pgvector/Qdrant).
- **Security guard (no access key, by design):** reviewers run this with
  zero credentials — there is no auth/key machinery to configure. Always-on
  guards: upload quarantine (zip-bomb/macro/active-PDF/image-bomb),
  extension + magic-byte checks, host validation, strict CSP/security
  headers, CORS allow-list, per-IP rate limit, request size/timeout caps,
  CSV formula-injection escaping, audit log, secret scan + dependency
  audit in CI. Full threat model + deployment checklist: `SECURITY.md`.
  Add auth/TLS before any real deployment.

## Setup (fresh clone → running)

### Easy setup (recommended) — clone, one run, done
```bash
git clone https://github.com/itsArman/ai-document-intelligence-system.git
cd ai-document-intelligence-system
# Windows: double-click START.bat      Linux/Mac: ./start.sh
```
That single run does everything: finds Python 3.12, creates `.venv`,
installs backend + frontend packages, starts backend (:8000) and
frontend (:5173), waits until healthy, and opens the dashboard at
http://localhost:5173. Ctrl+C stops both. Re-running START is fast —
installed packages are detected and skipped, it just starts.
Prerequisites: Python **3.12** and Node 22+ already on the machine
(the launcher checks and prints the exact install command if missing;
it never silently uses the wrong Python).
**Bangla OCR is set up automatically:** on Windows the launcher installs
Tesseract via winget when missing (`winget install -e --id
UB-Mannheim.TesseractOCR --silent`; the package installs to
`C:\Program Files\Tesseract-OCR`, so Windows may show **one UAC prompt —
approve it**; it ships only eng+osd data and does not set PATH), then
downloads `ben`+`eng` traineddata from the official
[tesseract-ocr/tessdata](https://github.com/tesseract-ocr/tessdata) repo
into project-local `tessdata/` (no admin needed) and points the backend
at it. On Linux/Mac it prints the exact install command
(`sudo apt install tesseract-ocr tesseract-ocr-ben` /
`brew install tesseract tesseract-lang`) and, once the binary exists,
downloads the data the same way. If any step fails (no winget, UAC
declined, no network) it prints manual steps and startup continues —
English OCR and Bangla digital-text extraction still work, and the
dashboard header says why Bangla OCR is not ready. Opt out with
`SKIP_BANGLA_OCR_INSTALL=1`.
Troubleshooting: Python 3.13+ cannot install the OCR library
(rapidocr-onnxruntime has no wheel) — install 3.12 alongside, e.g.
Windows `winget install -e --id Python.Python.3.12`; PowerShell
"scripts disabled" is avoided by using `npm.cmd`; if a port is already
in use, close the old backend/frontend window and run START again.
Flags: `START.bat --setup-only` / `./start.sh --no-browser`
(also `--backend-only`, `--frontend-only`).

### Manual setup
Prerequisites: Python 3.12 exactly (3.13+ has no rapidocr-onnxruntime wheel;
verified failure on Python 3.15), Node 22. On Windows with a newer Python,
install 3.12 alongside and create the venv with `py -3.12 -m venv .venv`. Installing the pinned pip/npm
dependencies below is expected; no system packages are required.

```bash
# 1) Backend
python3 -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
cd backend && ../.venv/bin/uvicorn app.main:app --port 8000
#    API docs: http://localhost:8000/docs   Health: /health   Ready: /ready

# 2) Frontend (new terminal)
cd frontend && npm ci && npm run dev       # http://localhost:5173
```
Windows PowerShell with scripts disabled: use `npm.cmd ci` and `npm.cmd run dev`
instead of `npm` (avoids changing the execution policy).



Sample files: binary samples (PNG/XLSX) are regenerated after cloning with
`python samples/generate_samples.py`.

Optional configuration: copy `.env.example` values into your shell
(`CORS_ORIGINS`, `ALLOWED_HOSTS`, `MAX_UPLOAD_MB`, `LLM_FALLBACK`,
`ARTICUL8_API_KEY`, …). None of it is required to run or review the
project — there is no access key to set. (`ARTICUL8_API_KEY` only
enables the optional external Articul8 advisory service; it does not
gate this project.)

Optional free local LLM (Ollama — no paid API, no key):
```bash
# Install Ollama from https://ollama.com/download (user-space tarball works:
# extract ollama-linux-amd64.tar.zst and put bin/ollama on PATH), then:
ollama pull qwen2.5:1.5b     # ~1 GB, CPU-friendly small model
ollama serve                  # http://127.0.0.1:11434
LLM_FALLBACK=ollama OLLAMA_MODEL=qwen2.5:1.5b \
  ../.venv/bin/uvicorn app.main:app --port 8000
```
Guardrails: temperature 0, strict JSON prompt (copy exactly, null if
absent), a value is accepted only if it literally appears in the source
text (grounded), the LLM never overwrites a rule-extracted value
(conflict → manual review), accepted fields show `source="llm_local"` at
0.60 confidence and still pass validation math. Timeout/unavailable
degrades gracefully. See `evaluation/llm_fallback_report.json`.

Docker (provided, **untested on the development host** — no Docker there):
`docker compose up --build` → frontend http://localhost:5173, API :8000.

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/documents/upload` | Multi-file upload, 202 + background jobs |
| GET | `/documents?limit&offset&status&manual_review` | Paginated, filterable list |
| GET | `/documents/{id}/status` | Polling status |
| GET | `/documents/{id}` | Full result, errors, text, metadata |
| GET | `/documents/{id}/history` | Processing + correction audit trail |
| PATCH | `/documents/{id}/correct` | Manual correction (re-validates, audit-logged) |
| POST | `/documents/{id}/reprocess` | Reprocess from stored original |
| GET | `/search?q=&mode=keyword\|semantic` | Keyword / TF-IDF semantic search |
| GET | `/documents/{id}/original` | Original file (inline preview) |
| GET | `/export?format=json\|csv` | Export ALL documents (every status), streamed |
| GET | `/stats` | Aggregate counts |
| GET | `/health` · `/ready` | Liveness (OCR engine) · readiness (DB) |

Errors are structured: `{"detail": {"code": "UNSUPPORTED_TYPE", "message": …}}`.

## Tests, evaluation, lint
```bash
.venv/bin/pip install -r backend/requirements-dev.txt
cd backend && ../.venv/bin/python -m pytest tests/ -q
cd .. && .venv/bin/python evaluation/run_evaluation.py          # labelled set
.venv/bin/python evaluation/ocr_robustness.py                   # degraded scans
.venv/bin/python evaluation/large_pdf_benchmark.py              # 1000-page PDF
ARTICUL8_API_KEY=... .venv/bin/python evaluation/articul8_live_check.py  # optional live Bivia check
.venv/bin/ruff check backend evaluation && .venv/bin/ruff format --check backend evaluation
cd frontend && npm run build
```
Sample files for manual testing: `samples/` (see `samples/README.md`),
including degraded scans in `samples/degraded/`.
CI workflow (`.github/workflows/ci.yml`) runs lint + tests + evaluation +
frontend build; it was YAML-validated locally but not executed on GitHub.

## Database
SQLite file at `backend/data.db` by default (`DATABASE_PATH` to override);
uploads in `backend/uploads/` (`UPLOAD_DIR`). Schema, ERD and indexes:
`docs_architecture.md`. `init_db()` creates/migrates idempotently on startup.

## Bangla OCR, fields, limits, export
- **Bangla (বাংলা) invoices:** extraction understands Bangla labels
  (ইনভয়েস নম্বর, তারিখ, সরবরাহকারী, ক্রেতা, উপমোট, ভ্যাট, সর্বমোট…),
  Bangla digits (০-৯), Bangla month names (16 নভেম্বর 2026 → 2026-11-16),
  receipt/recharge labels (পরিমাণ, খরচ, ট্রানজেকশন আইডি, সময়, প্রাপক)
  and টাকা/৳ → BDT (incl. ৳ misread as t/$/৮/চ before an amount). For
  scanned Bangla/mixed screenshots, **Tesseract `ben+eng` and RapidOCR
  are merged by position** — Bangla stays Bangla in its place,
  English/numbers stay English in theirs, original order preserved
  (e.g. `পরিমাণ ৳160.00`, `ট্রানজেকশন আইডি 76BQY54T`); clean English
  invoices keep the single-pass fast path. Easy setup installs Tesseract
  automatically (see above),
  and the backend auto-detects project-local `tessdata/` even when
  started manually. Without it the system still works (English OCR +
  Bangla digital-text extraction) and `/health` reports
  `bangla_ocr: {available: false, reason: tesseract_not_installed |
  ben_data_missing}`. Measured on synthetic
  Bangla scans: see `evaluation/bangla_ocr_report.json`
  (`evaluation/bangla_ocr_eval.py`). Latin invoice numbers on Bangla scans
  can be misread by ben+eng — flagged for review, never silently fixed.
- **Fields:** invoice number/date, due date, PO number, supplier/customer
  (+ address, phone, email, tax id), subtotal, tax, discount, shipping,
  total, amount paid, balance due, currency, payment terms, line items.
  **Line items with names** are parsed from pipe rows
  (`Widget A | 2 | 50.00 | 100.00`), `name x qty @ price = amount`,
  plain table rows (`Widget A 2 500.00 1000.00`, serial numbers,
  currency/thousand separators, whole-number prices), rows under a
  detected English/Bangla table header (Description/Quantity/Unit
  Price/Amount, পণ্যের নাম/পরিমাণ/দর/মোট — spreadsheet item tables keep
  their column meaning), and name+amount rows inside an item block.
  The block stops at subtotal/total/tax summary lines; missing
  qty/price stay null. Names show in the detail table and in the
  export `item_names` column (plus full `line_items` JSON).
  **Dynamic schema:** a document keeps however many fields it actually
  has — every other label/value pair (colon or screenshot-style, Bangla
  labels preserved, e.g. ব্যাংক, মোবাইল নম্বর) becomes its own field in
  `extra_fields`/`fields`; absent fields simply don't exist for that
  document (detail view shows present fields + missing required ones).
  In detail/review you can **add a custom field** and **remove a field**
  (`PATCH /documents/{id}/correct` with `action: set|remove`, audit-logged).
  Missing structured values = null, never invented.
  Validation math: total = subtotal + tax - discount + shipping.
- **Limits (env-configurable):** `MAX_FILES_PER_UPLOAD=2000`,
  `MAX_UPLOAD_MB=25` per file, `WORKER_CONCURRENCY` parallel workers;
  uploads stream to disk, PDFs/spreadsheets are
  processed before slow OCR images. Ambiguous slash dates are read
  day-first (BD convention) unless a part cannot be a month/day.
- **Lightweight performance modes:** `PERFORMANCE_MODE=light|balanced|max`
  (default **balanced**, sized for an office PC). OCR — the heavy part —
  runs **1 image at a time** in light/balanced (the ONNX engine is
  already multithreaded; 4 parallel OCR jobs peaked over 1.4 GB RSS in
  profiling, serial OCR peaks around 0.78 GB and is faster overall),
  while PDFs/spreadsheets still process in parallel. The OCR engine
  loads lazily on the first image (idle backend ~52 MB, health does not
  load it), Bangla merge uses 2 Tesseract passes instead of 4, OCR
  input is capped at 2000px (1600 light / 2400 max), and dashboard
  polling uses summary rows without `extracted_text`. `max` restores
  the old 4-worker/4-OCR behaviour. Dashboard header shows the mode.
- **Export:** one click exports **all** documents (every status) to a
  single CSV (UTF-8 BOM for Excel/Bangla) or JSON, streamed row by row:
  all fields, item names + line items, extra fields, validation errors, AI decision,
  and the full `extracted_text`. Or tick rows (select-all-on-page
  included; selection survives pagination/polling) and **Export
  selected** — `GET /export?format=csv&ids=id1,id2`, max 5000 ids,
  unknown ids ignored, empty/over-cap selection is a 400. CSV columns are
  the **union of all fields present** across the exported documents (core
  columns first, dynamic fields sorted, blank where a document lacks a
  field, `extracted_text` last); JSON carries each document's `fields`
  object as-is. Search covers dynamic field values too.
- **Delete:** **Delete selected** removes ticked records; **Clear all
  records** (type CLEAR to confirm) deletes every document, history and
  original file (`DELETE /documents` with `{"confirm": true}`;
  `POST /documents/delete-selected`). Queued/processing jobs for deleted
  documents finish harmlessly without recreating them.
- **Manual review popup:** clicking MANUAL REVIEW opens the original
  document beside the exact problem sections (missing/mismatch math/
  duplicate/cross-verify/low-confidence), editable in place; fixing and
  updating re-validates and clears the flag automatically when resolved.

## Troubleshooting
- **OCR_UNAVAILABLE** — reinstall deps: `.venv/bin/pip install -r backend/requirements.txt`;
  check `GET /health` → `ocr_engine`.
- **400 BAD_HOST** — accessing via a hostname/IP not in `ALLOWED_HOSTS`; add it there (see `SECURITY.md`).
- **Quarantined document** — upload guard flagged it (macro/zip-bomb/active PDF/image bomb); see its error code.
- **413 FILE_TOO_LARGE / 400 UNSUPPORTED_TYPE** — see limits in `.env.example`.
- **Frontend cannot reach API** — backend must run on :8000 (Vite proxies `/api`).
- **Slow first OCR** — ONNX models load on first use (~seconds); degraded
  scans intentionally run extra OCR passes (see metadata `ocr_passes_tried`).

## Known limitations (honest)
- All evaluation data is **synthetic**. Degraded variants are generated
  degradations of a clean invoice; real-world scan accuracy (handwriting,
  torn/folded paper, stamps over text, severe shadows) is **not measured**
  and not claimed. Handwriting is not supported.
- Regex extraction targets labelled invoice layouts; free-form layouts yield
  nulls + manual-review flags rather than guesses. Multi-frame TIFF: first
  frame only. Encrypted PDFs are rejected with a clear error.
- SQLite (WAL) + bounded in-process worker pool handle 2000-file batches
  on one host (measured below), but multi-host scale still needs the
  documented queue/PostgreSQL path; a 1000-page **scanned** PDF OCRs every page and needs the
  documented worker-queue scale-up (not benchmarked).
- Docker/compose and the GitHub CI workflow are provided but **untested**
  (no Docker/GitHub run on the development host; YAML syntax validated).
- Frontend build passes and the API was smoke-tested live, but the UI was
  **not screenshot-checked** (no browser on the development host).
- Auth is a single optional API key, not user accounts/roles; put the API
  behind TLS/a reverse proxy for any real deployment.
- Articul8 Bivia is advisory only and was live-verified on 6 synthetic
  feature summaries, not real documents; its probability is a model
  output, not a proven accuracy. The layer is disabled unless the
  candidate sets `ARTICUL8_API_KEY`; an outage degrades to rules alone.
- The local LLM is a small CPU model: slower per document than rules and
  weaker than large hosted models. Grounding guardrails reject invented
  values, but a grounded-yet-wrong pick (e.g. the wrong amount that does
  appear in the text) is possible — hence 0.60 confidence, validation
  math, and manual review on conflict. Optional and off by default.

See `docs_architecture.md` (diagrams, schema, scale-up), `AI_DISCLOSURE.md`
(AI-assisted development + prompts), `PROGRESS.md`, `CHANGELOG.md`.

# AI-Powered Document Intelligence System

Senior AI Engineer assessment project. Upload invoices (PDF/JPG/PNG/TIFF/XLSX/
XLS/CSV) — clean, skewed, rotated, blurred, noisy or faded scans — extract
structured fields, validate, cross-verify, search, correct and export, with
honest uncertainty handling: **missing fields are `null`, never invented;
uncertain records are flagged `MANUAL_REVIEW_REQUIRED`.**

## Measured results (synthetic data, real measurements — see `evaluation/`)
- **Tests:** full pytest suite passing — run
  `cd backend && ../.venv/bin/python -m pytest tests/ -q` for the current
  count (processing, OCR incl. degraded scans, spreadsheet registers,
  multi-invoice splitting, extraction, validation, API, security,
  persistent queue, embeddings, failure scenarios, Articul8 advisory
  layer + local-LLM guardrails).
- **Extraction evaluation:** 20 labelled synthetic invoices, 20/20 success,
  **99.37% field accuracy**, **0.0054 s/document average**,
  **P95 0.012 s**, max 0.0535 s (`evaluation/evaluation_report.json`,
  per-document seconds stored; re-run 31 Dec 2026).
- **Degraded-scan OCR:** 13/13 variants (clean, skew 3°/7°/−5°, rotated
  90°/180°, blurred, noisy, low-contrast, dark, JPEG q30, low-res,
  blur+skew+low-contrast) extract **all 9 checked fields correctly**
  (`evaluation/ocr_robustness_report.json`, per-variant detail included).
- **Large PDF:** 1000-page digital PDF processed page-by-page in **0.11 s**
  (8,791.4 pages/s, peak RSS 58.0 MB) (`evaluation/large_pdf_report.json`).
- **Expanded category evaluation (synthetic):** varied layouts, scanned
  images, line items, register rows and multi-invoice files each
  **100% field accuracy** on their labelled cases; label-less rules-only
  37.5% (the LLM stage exists for those — next bullet)
  (`evaluation/expanded_report.json`).
- **Scanned PDF:** 20-page image-only PDF (one invoice/page) → 20 records,
  no failed pages; page-wise parallel OCR (balanced, 2 at a time)
  **37.2 s vs 46.94 s serial (1.26×)** on this host. A real compressed
  **1000-page scanned PDF was also measured end-to-end** (grayscale JPEG,
  ~95 KB/page, 97 MB total — inside the 200 MB upload limit, which holds
  ~2,100 pages at this density): **1000 records, 0 failed pages, invoice
  number and total exact on 1000/1000 pages**, 81.07 minutes
  (4,864.02 s) pipeline time on a shared loaded 4-vCPU host
  (0.206 pages/s, 4.86 s/page; a loaded-host floor,
  not a dedicated-machine figure) (`evaluation/scanned_pdf_report.json`,
  `measured_1000_page_run`; rerun `evaluation/scanned_1000_benchmark.py`).
- **Free local LLM extraction (live, synthetic free-form set):** rules-only
  field accuracy **35.42%** → rules + Ollama `qwen2.5:1.5b` **95.83%**
  (6 paragraph/email-style invoices, 8 fields each); average
  **11.525 s/document** over the 6 cases on this loaded 4-CPU/no-GPU
  host — that average includes the 32.439 s first case (32,416.3 ms
  LLM latency, first-call model load) and one 0.0 s rules-only control
  (`not_needed`); the other LLM-invoked cases took 7.902–10.591 s each
  (`evaluation/llm_fallback_report.json`, failures included).
- **Articul8 Bivia advisory decisions (live, synthetic):** 6/6 scenarios
  decided sensibly — clean invoice AUTO_APPROVE (p=0.9921), total mismatch /
  missing fields / duplicate MANUAL_REVIEW (p=0.9726–0.9898), receipt-like
  document RECEIPT (p=0.9653), ambiguous-total candidate pick matching the
  extracted total (p=0.9959); API latency 51.2–54.5 ms (1,858.8 ms for the
  candidate question) (`evaluation/articul8_decision_report.json`).

All datasets are synthetic and labelled as such; no real invoices were
available. Accuracy on real-world scans (handwriting, severe damage) is not
claimed — see Known limitations.

## Stack & design decisions
Alternatives to the suggested technologies are explicitly allowed by the
brief; full rationale table in `docs_architecture.md`.
- **Backend:** Python FastAPI + SQLite by default (zero hassle);
  PostgreSQL via `DATABASE_URL` + optional `psycopg` (same schema/queries).
  FastAPI chosen for the Python OCR/spreadsheet ecosystem in one process.
- **Multi-invoice files:** a PDF/image containing several invoices splits
  into one record per invoice (`part_index/part_total`, shared source
  file); register spreadsheets (header + one invoice per row) split per
  row — the header is never data. A multi-page single invoice does not
  split (same/repeated or absent invoice number on continuation pages).
- **Multi-page TIFF:** every frame is OCR'd with `[Page n]` markers;
  frames beyond `MAX_TIFF_FRAMES` (default 50) flag manual review
  instead of being silently dropped.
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
- **Spreadsheets:** pandas/openpyxl (+xlrd for .xls), all sheets.
  Register-style sheets (Invoice Number/Date/Supplier/…/Total header,
  English or Bangla) become one record per row with columns mapped;
  single-invoice sheets keep label:value normalisation so the same
  extraction rules apply to PDF, Excel and CSV (PDF↔Excel cross-check
  then works per invoice/row).
- **Extraction:** rule/regex-first with label synonyms (Bill No, Amount
  Payable, VAT, Vendor, Billed To…), date formats normalised to ISO
  (`15/12/2026`, `20 Dec 2026`, …), currency symbols (৳/Tk→BDT, $→USD, €, £),
  thousand separators, OCR digit-confusion tolerance, per-field
  `confidence` + `source`. **Structured LLM extraction is a first-class
  pipeline stage:** a local Ollama model is auto-detected at startup/health
  (`LLM_MODE=auto`, default) and asked only for missing/low-confidence
  fields (label-less invoices), with source-text grounding verification —
  ungrounded values are rejected, rule values are never overwritten.
  No Ollama/model → rules-only, stated honestly in `/health` and the
  dashboard; never faked. No paid API, no key. **Plainly: label-less /
  free-form invoices need the local LLM active** — without Ollama their
  main fields stay null and the document is flagged for manual review
  by design (nothing is invented).
- **Validation:** missing fields, invalid numerics, duplicate invoice
  numbers, subtotal+tax vs total, line-item sums and per-item math, plus
  PDF-PDF / PDF-Excel cross-verification by invoice number.
- **Background jobs:** persistent DB job queue — jobs are claimed from a
  `jobs` table, so queued/processing work **survives a restart**
  (recovered on startup). Redis/RQ is an optional scale-out profile
  (`QUEUE_BACKEND=rq`, `docker compose --profile scale`).
- **Search:** keyword + semantic. Easy setup installs `fastembed` **by
  default** (`SKIP_EMBEDDINGS=1` opts out), so documents get real local
  embeddings (`BAAI/bge-small-en-v1.5`, 384-dim; the ~130 MB model
  downloads lazily on the first semantic search, status in `/health`)
  and semantic search ranks by embedding cosine. If the package/model
  is unavailable, TF-IDF lexical fallback is used and labelled
  `semantic_tfidf` in API/UI — never presented as embeddings. The
  dashboard shows the actual search mode as a badge
  (keyword / semantic-embeddings / semantic-TF-IDF-fallback) plus each
  result's score, and structured filters (currency, min/max total,
  invoice-date from/to) combine with the query via
  `GET /search?q=&mode=&currency=&min_total=&max_total=&date_from=&date_to=`.
- **Large scanned PDFs:** page-wise parallel OCR bounded by performance
  mode, pages streamed render→OCR→release with a bounded number in
  flight (never all rendered pages in RAM), persisted progress
  (`pages_done/pages_total/failed_pages` in status + dashboard),
  per-page text cache so reprocess **resumes** finished pages and
  retries only failed/missing ones. Density note: at ~95 KB/page
  (150 dpi grayscale JPEG) a 1000-page scan is ~97 MB and fits the
  200 MB upload limit (~2,100 pages); uncompressed/high-dpi scans hit
  the size limit far sooner — compress before upload.
- **Security guard (no access key by default):** reviewers run this with
  zero credentials. Optional `AUTH_ENABLED=1` + `AUTH_API_KEY` adds an
  API-key check for real deployments; it is off unless the operator
  turns it on. Always-on
  guards: upload quarantine (zip-bomb/macro/active-PDF/image-bomb),
  extension + magic-byte checks, host validation, strict CSP/security
  headers, CORS allow-list, per-IP rate limit, request size/timeout caps,
  CSV formula-injection escaping, audit log, secret scan + dependency
  audit in CI. Full threat model + deployment checklist: `SECURITY.md`.
  Enable the optional auth + TLS before any real deployment.

## Setup (fresh clone → running)

### Easy setup (recommended) — clone, one run, done
```bash
git clone https://github.com/itsArman/ai-document-intelligence-system.git
cd ai-document-intelligence-system
# Windows: double-click START.bat      Linux/Mac: bash start.sh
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
Flags: `START.bat --setup-only` / `bash start.sh --no-browser`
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
(`CORS_ORIGINS`, `ALLOWED_HOSTS`, `MAX_UPLOAD_MB`, `LLM_MODE`,
`DATABASE_URL`, `AUTH_ENABLED`, `ARTICUL8_API_KEY`, …). None of it is
required to run or review the project — auth is off by default and
there is no access key to set. (`ARTICUL8_API_KEY` only enables the
optional external Articul8 advisory service; it does not gate this
project.) Optional scale/AI extras live in
`backend/requirements-optional.txt` (fastembed, psycopg, redis, rq).

Free local LLM extraction (Ollama — no paid API, no key): the launcher
checks for Ollama and offers the one-time model pull; the backend
auto-detects a reachable Ollama + pulled model (`LLM_MODE=auto` default,
`off` disables, `ollama` forces). Manual equivalent:
```bash
# Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:1.5b     # ~1 GB, CPU-friendly small model
ollama serve                  # http://127.0.0.1:11434
# just start the backend — /health reports llm: {active, reason, model}
```
Guardrails: temperature 0, strict JSON prompt (copy exactly, null if
absent), a value is accepted only if it literally appears in the source
text (grounded), the LLM never overwrites a rule-extracted value
(conflict → manual review), accepted fields show `source="llm_local"` at
0.60 confidence and still pass validation math. Timeout/unavailable
degrades gracefully. See `evaluation/llm_fallback_report.json`.

Docker (provided, **not live-tested** — no Docker on the development
host; compose files are reviewed/unit-checked only):
`docker compose up --build` → frontend http://localhost:5173, API :8000.
Scale-out profile (PostgreSQL + Redis + RQ worker — likewise
**not live-tested** against real servers here; code paths are
unit-tested with fakes):
`docker compose --profile scale up --build` with `DATABASE_URL` and
`QUEUE_BACKEND=rq` set on the backend (see `docker-compose.yml`).

## API
| Method | Path | Purpose |
|---|---|---|
| POST | `/documents/upload` | Multi-file upload, 202 + background jobs |
| GET | `/documents?limit&offset&status&manual_review` | Paginated, filterable list |
| GET | `/documents/{id}/status` | Polling status + page progress/failed pages + part info |
| GET | `/documents/{id}` | Full result, errors, text, metadata |
| GET | `/documents/{id}/history` | Processing + correction audit trail |
| PATCH | `/documents/{id}/correct` | Manual correction (re-validates, audit-logged) |
| POST | `/documents/{id}/reprocess` | Reprocess from stored original |
| GET | `/search?q=&mode=keyword\|semantic&currency=&min_total=&max_total=&date_from=&date_to=` | Keyword / semantic (embeddings, else TF-IDF labelled) + structured filters; response carries `mode` and per-result `score` |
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
.venv/bin/python evaluation/expanded_evaluation.py              # per-category set
.venv/bin/python evaluation/realistic_evaluation.py             # mobile-photo simulations (35/35 fields, synthetic)
.venv/bin/python evaluation/scanned_pdf_benchmark.py            # 20-page scanned PDF
.venv/bin/python evaluation/ocr_robustness.py                   # degraded scans
.venv/bin/python evaluation/large_pdf_benchmark.py              # 1000-page PDF
ARTICUL8_API_KEY=... .venv/bin/python evaluation/articul8_live_check.py  # optional live Bivia check
.venv/bin/ruff check backend evaluation && .venv/bin/ruff format --check backend evaluation
cd frontend && npm run build
```
Sample files for manual testing: `samples/` (see `samples/README.md`),
including degraded scans in `samples/degraded/`.
CI workflow (`.github/workflows/ci.yml`) runs lint + tests + evaluation +
frontend build + dependency/secret audits on GitHub.

## Database
SQLite file at `backend/data.db` by default (`DATABASE_PATH` to override);
uploads in `backend/uploads/` (`UPLOAD_DIR`). PostgreSQL: install
`backend/requirements-optional.txt`, set
`DATABASE_URL=postgresql://user:pass@host/db` — same schema/queries,
placeholder translation in `backend/app/db.py`. Tables include
`documents` (with `parent_id/part_index/part_total` for multi-invoice
parts and `embedding_json`), `jobs` (persistent queue), `page_cache`
(large-PDF resume), history and audit log. Schema/ERD:
`docs_architecture.md`. `init_db()` creates/migrates idempotently.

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
  `MAX_UPLOAD_MB=200` per file (streamed to disk; oversize fails that
  file only in a batch, clear 413 for single upload),
  `WORKER_CONCURRENCY` parallel workers;
  uploads stream to disk, PDFs/spreadsheets are
  processed before slow OCR images. Ambiguous slash dates are read
  day-first (BD convention) unless a part cannot be a month/day.
- **Lightweight performance modes:** `PERFORMANCE_MODE=light|balanced|max`
  (default **balanced**, sized for an office PC). OCR — the heavy part —
  runs **1 image at a time in light, 2 in balanced** (page-wise parallel
  for large scanned PDFs; each ONNX session is thread-capped to avoid
  contention — measured 1.26× on a 20-page scanned PDF), 4 in max.
  PDFs/spreadsheets process in parallel on the worker pool. The OCR engine
  loads lazily on the first image (idle backend ~52 MB, health does not
  load it), Bangla merge uses 2 Tesseract passes instead of 4, OCR
  input is capped at 2000px (1600 light / 2400 max), and dashboard
  polling uses summary rows without `extracted_text`. `max` restores
  the old 4-worker/4-OCR behaviour. Dashboard header shows the mode.
- **Export:** one click exports **all** documents (every status) to a
  formatted **Excel (.xlsx)** workbook (styled/frozen/filterable header,
  sensible column widths, fixed row height, real numbers/dates,
  manual-review highlighting), a single CSV (UTF-8 BOM for Excel/Bangla,
  `extracted_text` newlines flattened to ` | ` so rows stay one line
  tall), or JSON, streamed row by row:
  all fields, item names + line items, extra fields, validation errors, AI decision,
  and the full `extracted_text`. Or tick rows (select-all-on-page
  included; selection survives pagination/polling) and **Export
  selected** — `GET /export?format=xlsx|csv|json&ids=id1,id2`, max 5000 ids,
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
- Regex extraction targets labelled invoice layouts; label-less layouts
  rely on the local LLM stage when Ollama is present, otherwise nulls +
  manual-review flags rather than guesses. Encrypted PDFs are rejected
  with a clear error. Multi-invoice splitting needs invoice-number
  evidence; two totals with no numbers flag `POSSIBLE_MULTI_INVOICE`.
- Default SQLite + DB job queue handle 2000-file batches on one host;
  multi-host scale uses the optional PostgreSQL + Redis/RQ profile
  (implemented, Docker-untested here). A compressed 1000-page
  **scanned** PDF is measured (81.07 min on a shared loaded host, 0 failed
  pages — see above); throughput on a dedicated machine is unmeasured,
  and uncompressed scans hit the 200 MB upload limit much sooner.
- Docker/compose, PostgreSQL and Redis/RQ are provided but **not
  live-tested** (no Docker/live servers on the development host);
  their code paths are unit-tested with fakes only. Treat the
  scale-out profile as implemented-but-unproven until run live.
- Frontend build passes; the UI was screenshot-checked headlessly for
  the walkthrough (`WALKTHROUGH.md`), not in a headed desktop browser.
- Auth is a single optional API key, not user accounts/roles; put the API
  behind TLS/a reverse proxy for any real deployment.
- **Pillow CVE-2026-137940**: pip-audit flags Pillow 13.0.0 (ImageMath
  crash). This codebase never calls `ImageMath` (grep-verified), so
  practical risk is low; no fixed release was installable from the
  package index at last check (13.1.0 not published there), so CI
  ignores this one CVE with a justification comment. Upgrade the pin
  as soon as a fixed Pillow is available.
- Compose binds backend/frontend to `127.0.0.1` only; PostgreSQL and
  Redis publish no host ports (internal network only) and the scale
  profile requires `POSTGRES_PASSWORD` from the environment (no
  default). Containers run as non-root users.
- Articul8 Bivia is advisory only and was live-verified on 6 synthetic
  feature summaries, not real documents; its probability is a model
  output, not a proven accuracy. The layer is disabled unless the
  candidate sets `ARTICUL8_API_KEY`; an outage degrades to rules alone.
- Line-item name extraction was measured during development on a
  66-document / 158-item sample (2.5% → 77.8% exact name match, recorded
  as an aggregate in `CHANGELOG.md` 1.8.0), but that run's script and
  per-document JSON were not kept in this repo, so the figure is not
  independently reproducible from `evaluation/` and no
  `line_item_report.json` is fabricated from the aggregate. The
  reproducible line-item evidence here is the `line_items` category in
  `evaluation/expanded_report.json` (2 files, 16/16 fields).
- The local LLM is a small CPU model: slower per document than rules and
  weaker than large hosted models. Grounding guardrails reject invented
  values, but a grounded-yet-wrong pick (e.g. the wrong amount that does
  appear in the text) is possible — hence 0.60 confidence, validation
  math, and manual review on conflict. Auto-detected when present;
  rules-only (and labelled as such) when absent.

See `docs_architecture.md` (diagrams, schema, scale-up), `AI_DISCLOSURE.md`
(AI-assisted development + prompts), `SECURITY.md`, `CHANGELOG.md`.

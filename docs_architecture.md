# Architecture

## System overview
```mermaid
flowchart LR
  UI[React/Vite dashboard] -->|upload / poll / search / correct / export| API[FastAPI REST API]
  API -->|validate type+size, store file, enqueue| JOBS[Persistent DB job queue; optional Redis/RQ]
  JOBS --> PROC[Processing layer]
  PROC --> PDF[PyMuPDF page-by-page]
  PROC --> OCR[Multi-pass OCR: RapidOCR + OpenCV preprocessing, Tesseract fallback]
  PROC --> SHEET[pandas/openpyxl/xlrd, all sheets]
  PDF --> EXT[Extraction: synonyms, dates, currency, confidence+source, null if missing]
  OCR --> EXT
  SHEET --> EXT
  EXT --> VAL[Validation: missing, math, duplicates, PDF-PDF / PDF-Excel cross-verify]
  EXT -.->|missing/low-confidence fields only, grounded values only| LLM[Local LLM stage: Ollama qwen2.5:1.5b, auto-detected]
  LLM -.-> VAL
  VAL --> AI[Advisory AI: Articul8 Bivia choice API, optional]
  AI -.->|feature summary only, never raw text| BIVIA[api.articul8.ai/bivia/choice]
  VAL --> DB[(SQLite default / PostgreSQL via DATABASE_URL)]
  AI --> DB
  API --> SEARCH[Keyword + semantic + structured filters currency/total/date: embeddings if installed, else TF-IDF labelled, mode+score returned]
  SEARCH --> DB
  API --> EXPORT[JSON / CSV export]
```

## Request / job sequence
```mermaid
sequenceDiagram
  participant U as User (React UI)
  participant A as FastAPI API
  participant J as Job queue worker
  participant P as Processing + OCR
  participant D as DB (SQLite/PostgreSQL)
  U->>A: POST /documents/upload (multi-file)
  A->>A: extension allow-list, size limit, filename sanitisation
  A->>D: create document (status=queued) + history event
  A-->>U: 202 {documents:[{id,status:queued}]}
  A->>D: enqueue job (persistent)
  J->>D: claim oldest queued job
  J->>D: status=processing
  J->>P: process_document_parts (split multi-invoice/register/TIFF frames)
  P-->>J: one part per invoice + metadata (progress, failed pages, OCR pass)
  J->>J: extract per part (rules + auto-detected local-LLM grounded fill), validate, cross-verify
  J->>J: rules decide manual_review; optional Bivia second opinion (can only raise review)
  J->>D: part records completed, result, errors, manual_review, ai_decision, history; job done
  U->>A: GET /documents/{id}/status (poll)
  U->>A: PATCH /documents/{id}/correct (optional, audit-logged)
```

## Multi-pass OCR design
Clean scans should be fast; degraded scans get more work, automatically:

1. **Original** image (upscaled if tiny).
2. **Enhanced** variant: grayscale → CLAHE contrast → upscale → unsharp mask.
3. Only if the best score is still weak: **deskew** (angle estimated from
   foreground pixels), **adaptive threshold**, **denoise + sharpen**,
   **90/270/180 rotations**, **inversion** for dark-background scans.

Each pass is scored by extractable invoice fields + keyword hits + mean OCR
confidence, minus penalties for glued tokens (`CareHomeServices`), suspicious
confusions (`1NV-…`), over-long name fields and validation errors. The
best-scoring pass wins; the chosen pass and passes tried are stored in
`processing_meta` and shown in the UI. Measured results on 13 synthetic
degraded variants: `evaluation/ocr_robustness_report.json`.

## Database schema (ERD)
```mermaid
erDiagram
  documents ||--o{ processing_history : "has"
  documents {
    TEXT id PK
    TEXT filename
    TEXT file_type
    INTEGER size_bytes
    TEXT content_hash "SHA-256 of original, indexed; duplicate-content guard"
    TEXT status "queued|processing|completed|failed|quarantined"
    TEXT parent_id "multi-invoice source record"
    INTEGER part_index
    INTEGER part_total
    TEXT embedding_json "optional semantic vector"
    TEXT invoice_number "indexed, synced from result"
    TEXT extracted_text
    TEXT result_json "structured fields + line_items + _field_meta"
    TEXT validation_errors "JSON list of {code,field,message}"
    INTEGER manual_review
    TEXT error
    TEXT processing_meta "pages / OCR pass / sheets"
    TEXT ai_decision_json "Articul8 advisory verdict/probability/agreement"
    TEXT created_at
    TEXT updated_at
  }
  processing_history {
    INTEGER id PK
    TEXT document_id FK
    TEXT event "queued|processing|completed|failed|correction|updated"
    TEXT detail
    TEXT created_at
  }
  jobs {
    TEXT id PK
    TEXT document_id FK
    TEXT status "queued|processing|done|failed"
    INTEGER attempts
    TEXT worker
  }
  page_cache {
    TEXT document_id PK
    INTEGER page PK
    TEXT text "per-page OCR text for resume/retry"
  }
  audit_log {
    INTEGER id PK
    TEXT event
    TEXT ip
    TEXT detail
  }
```
Multi-invoice parts are sibling `documents` rows sharing one stored
original (`parent_id` = first part). Register rows and TIFF frames use
the same part mechanism.
Indexes: `status`, `created_at`, `invoice_number`, `manual_review`,
`content_hash`, `processing_history(document_id)`. `init_db()` creates
everything idempotently and migrates older databases in place (adds
`invoice_number` + `content_hash`, backfills invoice numbers).

## Design decisions vs suggested technologies
The brief suggests React/Next.js, Node/NestJS, Python OCR, pandas/openpyxl, an
LLM API, PostgreSQL/MongoDB, Redis/BullMQ and a vector DB, and explicitly
allows alternatives with explanation:

| Suggested | Chosen | Why |
|---|---|---|
| React/Next.js | React + Vite | Same UI capability, lighter than Next for a dashboard SPA |
| Node/NestJS | Python FastAPI | OCR + spreadsheet ecosystem in one process/language |
| Python OCR tools | RapidOCR (ONNX, pip-only) + OpenCV preprocessing, Tesseract fallback | No system binary needed; models bundled in the pip package |
| pandas/openpyxl | pandas/openpyxl/xlrd | As suggested, all sheets |
| LLM API | Rule/regex-first + free local Ollama `qwen2.5:1.5b` structured extraction auto-detected when present (no paid API/key) + Articul8 Bivia choice API as advisory second opinion | Deterministic rules authoritative and auditable; LLM fills only missing/low-confidence fields with grounded values; Bivia (choice-only, not an LLM) can only raise manual review |
| PostgreSQL/MongoDB | SQLite default, PostgreSQL via `DATABASE_URL` | Zero-setup default; same schema/queries, placeholder translation layer |
| Redis/BullMQ | Persistent DB job queue default; Redis/RQ optional profile | Jobs survive restart with no extra service; RQ for multi-host scale |
| Vector DB | Local embeddings (fastembed bge-small, optional) stored per document; TF-IDF labelled fallback | Real semantic ranking without a service; pgvector/Qdrant if corpus outgrows in-DB vectors |

## Advisory AI + local LLM design
- **Articul8 Bivia** (`backend/app/articul8_client.py` + `ai_decision.py`):
  choice questions only — routing, document type, advisory total-candidate
  pick (never applied). Compact feature summary only (privacy); 5 s
  timeout, no retries, circuit breaker, env key, disabled by default.
  Disagreement/abstain/low probability raises manual review; rules can
  never be overruled into auto-approval. Persisted per document, shown in
  UI, agreement rate in `/stats`. Live synthetic check:
  `evaluation/articul8_decision_report.json` (6/6 sensible decisions).
- **Free local LLM** (`backend/app/llm_local.py`): Ollama `qwen2.5:1.5b`
  (~1 GB, CPU), temperature 0, strict JSON prompt, asked only for
  missing/low-confidence fields. Values accepted only if grounded in the
  source text; never overwrites rule values (conflict → manual review);
  `source="llm_local"`, 0.60 confidence, validation math still applies.
  Auto-detected when Ollama + model are present, graceful rules-only
  when unavailable (labelled in /health). Measured on a
  synthetic free-form set: `evaluation/llm_fallback_report.json`.

## Scale-up path
- Workers: Redis/RQ profile (`QUEUE_BACKEND=rq`, compose `--profile
  scale`); OCR is CPU-bound, scale worker replicas horizontally.
  Default DB queue already survives restarts on one host.
- Database: PostgreSQL via `DATABASE_URL`; pgvector if embedding corpus
  outgrows in-DB JSON vectors.
- Storage: object storage (S3/MinIO) for originals instead of local disk.
- API: reverse proxy with TLS; optional built-in API key
  (`AUTH_ENABLED=1`, off by default for assessment review), rate
  limiting, per-tenant isolation if multi-company.
- A 1000-page **digital** PDF processes page-by-page in 0.11 s
  (measured, `evaluation/large_pdf_report.json`). Scanned PDFs OCR
  page-wise in parallel with persisted progress + resume. The
  1000-page scanned case is a **real measured run, not an
  extrapolation**: 97.19 MB compressed grayscale-JPEG PDF (~94.9
  KB/page), 1000 records, 0 failed pages, invoice number + total exact
  on 1000/1000 pages, 4,864.02 s pipeline (81.07 min, 0.206 pages/s)
  on a shared loaded 4-vCPU host, peak RSS 1,937 MB
  (`measured_1000_page_run` in `evaluation/scanned_pdf_report.json`;
  the older 20-page extrapolation in that file is superseded).

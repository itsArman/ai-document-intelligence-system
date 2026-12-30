# Architecture

## System overview
```mermaid
flowchart LR
  UI[React/Vite dashboard] -->|upload / poll / search / correct / export| API[FastAPI REST API]
  API -->|validate type+size, store file, queue job| JOBS[BackgroundTasks job runner]
  JOBS --> PROC[Processing layer]
  PROC --> PDF[PyMuPDF page-by-page]
  PROC --> OCR[Multi-pass OCR: RapidOCR + OpenCV preprocessing, Tesseract fallback]
  PROC --> SHEET[pandas/openpyxl/xlrd, all sheets]
  PDF --> EXT[Extraction: synonyms, dates, currency, confidence+source, null if missing]
  OCR --> EXT
  SHEET --> EXT
  EXT --> VAL[Validation: missing, math, duplicates, PDF-PDF / PDF-Excel cross-verify]
  EXT -.->|missing/low-confidence fields only, grounded values only| LLM[Free local LLM: Ollama qwen2.5:1.5b, optional]
  LLM -.-> VAL
  VAL --> AI[Advisory AI: Articul8 Bivia choice API, optional]
  AI -.->|feature summary only, never raw text| BIVIA[api.articul8.ai/bivia/choice]
  VAL --> DB[(SQLite, PostgreSQL-ready schema, indexed)]
  AI --> DB
  API --> SEARCH[Keyword + TF-IDF semantic search]
  SEARCH --> DB
  API --> EXPORT[JSON / CSV export]
```

## Request / job sequence
```mermaid
sequenceDiagram
  participant U as User (React UI)
  participant A as FastAPI API
  participant J as Background job
  participant P as Processing + OCR
  participant D as SQLite
  U->>A: POST /documents/upload (multi-file)
  A->>A: extension allow-list, size limit, filename sanitisation
  A->>D: create document (status=queued) + history event
  A-->>U: 202 {documents:[{id,status:queued}]}
  A->>J: run_job(doc_id)
  J->>D: status=processing
  J->>P: process_document (magic-byte sniff, then PDF/OCR/spreadsheet)
  P-->>J: text + metadata (pages / OCR pass chosen / sheets)
  J->>J: extract fields (rules; optional local-LLM grounded fill), validate, cross-verify
  J->>J: rules decide manual_review; optional Bivia second opinion (can only raise review)
  J->>D: status=completed, result, errors, manual_review, ai_decision, history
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
    TEXT status "queued|processing|completed|failed"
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
```
Indexes: `status`, `created_at`, `invoice_number`, `manual_review`,
`processing_history(document_id)`. `init_db()` creates everything idempotently
and migrates older databases in place (adds `invoice_number` + backfills).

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
| LLM API | Rule/regex-first + optional free local Ollama `qwen2.5:1.5b` (disabled by default, no paid API/key) + Articul8 Bivia choice API as advisory second opinion | Deterministic rules authoritative and auditable; LLM fills only missing/low-confidence fields with grounded values; Bivia (choice-only, not an LLM) can only raise manual review |
| PostgreSQL/MongoDB | SQLite, PostgreSQL-ready schema | Zero-setup demo; plain types + JSON-as-TEXT make migration a connection change |
| Redis/BullMQ | FastAPI BackgroundTasks + DB job status + polling | No extra service for MVP scale; queue is the documented scale-up |
| Vector DB | TF-IDF cosine semantic search | Local, verified, no embedding service; pgvector/Qdrant is the scale-up |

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
  Optional, off by default, graceful when unavailable. Measured on a
  synthetic free-form set: `evaluation/llm_fallback_report.json`.

## Scale-up path (documented, not in this MVP)
- Workers: Celery/RQ + Redis (or BullMQ) instead of in-process BackgroundTasks;
  OCR is CPU-bound, so scale worker replicas horizontally.
- Database: PostgreSQL (schema already compatible), pgvector for embeddings.
- Storage: object storage (S3/MinIO) for originals instead of local disk.
- API: run behind a reverse proxy with TLS; add real auth (none is built in, by design for assessment review),
  keep rate limiting, add per-tenant isolation if multi-company.
- A 1000-page **digital** PDF processes page-by-page in well under a second
  (measured, `evaluation/large_pdf_report.json`). A 1000-page **scanned** PDF
  OCRs every page and belongs on the worker queue — not benchmarked here.

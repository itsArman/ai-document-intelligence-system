# AI-Assisted Development Disclosure

This project was built with AI assistance (Muse, an AI agent) under the
candidate's direction, as the assessment explicitly permits with disclosure.
The candidate reviewed the plan, chose the scope/stack trade-offs, ordered the
professional hardening pass, and is responsible for explaining every design
decision in the walkthrough.

## Prompts used (summary)
- "Build a document intelligence MVP: FastAPI + SQLite + React/Vite, Tasks 1-7,
  tests must pass, evaluation on a labeled synthetic dataset with real measured
  numbers only, missing fields = null, uncertain records flagged
  MANUAL_REVIEW_REQUIRED, no invented metrics/references."
- "Check the built tool against the brief — will it work 100%?" — audit found
  the OCR gap (Tesseract not installed); fixed with pip-only RapidOCR and
  verified end-to-end on samples.
- "Pin to pin top to bottom project carefully professional build kor, japsa
  clean baka joka sob jate kaj kore" (build it carefully/professionally so
  blurry, clean, crooked — all kinds of scans work) + "since the brief sets no
  fixed bounds, add everything needed to do it professionally" — the hardening
  pass: multi-pass OCR preprocessing, degraded-scan evaluation set, extraction
  synonyms/date/currency robustness, API security, large-PDF benchmark,
  dashboard UI, Docker/CI/lint/pinned deps, full documentation.
- Debugging was driven by failing pytest output and degraded-variant results
  (pipe-character OCR confusions, glued names, score ranking), fixed in code,
  not by weakening tests. Failures are reported in the evaluation reports,
  not hidden.

- "Articul8 re kaje laga taile to bugless professional hobe aro unique
  upgraded system" (use Articul8 for a more unique upgraded professional
  system) + "Free LLM bosa taile" (then install a free LLM too) — the
  advisory Bivia decision layer and the guarded free local LLM fallback.
  "Bugless" is not claimed; see README limitations.

## LLM / AI use inside the product
Extraction is rule/regex-first. Two AI components, neither uses a paid
API in the repo:

1. **Free local LLM structured extraction** (`backend/app/llm_local.py`):
   Ollama `qwen2.5:1.5b` on CPU, **auto-detected** when a local Ollama
   server + pulled model are present (`LLM_MODE=auto` default; `off`
   disables). Asked only
   for missing/low-confidence fields. Exact prompt template:
   "You extract invoice fields from a document. Reply with ONLY a JSON
   object, no explanation, with exactly these keys and types: {schema}.
   Copy every value EXACTLY as it appears in the document text. If a field
   is not present in the text, use null. Never calculate, never guess,
   never invent a value that is not written in the text. Document text:
   --- {text} ---" (temperature 0). Returned values are accepted only if
   grounded in the source text; the LLM never overwrites rule values.
   When Ollama/model is absent the pipeline runs rules-only and
   `/health`/dashboard say so (`llm.reason`); output is never faked.
   Semantic-search embeddings (optional `fastembed`,
   `BAAI/bge-small-en-v1.5`) are a local model too; without it search
   falls back to TF-IDF and is labelled as such.
2. **Articul8 Bivia advisory decisions** (`backend/app/articul8_client.py`,
   `ai_decision.py`): Bivia is a choice decision API, not a general LLM.
   Questions sent (with a compact feature summary appended — field
   presence, error codes, math consistency, OCR pass/confidence, duplicate/
   cross-verify flags; never raw text/names/amounts):
   - Routing: "…how should the document be routed? AUTO_APPROVE … /
     MANUAL_REVIEW … / REJECT_DOCUMENT … Summary: {feature summary}"
   - Document type: "…what type of document is it most likely to be?
     INVOICE / RECEIPT / OTHER / UNCERTAIN … Summary: {feature summary}"
   - Total candidate: "An invoice contains several different
     total-labelled amounts. Which candidate is most likely the true final
     total payable? Candidates: {label/position/math descriptions}"
   Rules remain authoritative; AI disagreement/abstention/low probability
   only raises manual review. Live verification used synthetic summaries
   only (`evaluation/articul8_decision_report.json`); the candidate's own
   `ARTICUL8_API_KEY` env enables it in the project — no key is in the repo.

- External-review pass (another AI reviewer tested the repo and reported
  gaps: multi-invoice files losing records, register CSV header-as-data,
  multi-page TIFF first-frame-only, LLM not in the main pipeline,
  large scanned-PDF speed/progress, queue/search/database/auth/evaluation
  upgrades, personal notes in the repo, README contradictions). Each
  claim was reproduced first, then fixed with tests; measured results
  are in `evaluation/` (expanded category report, scanned-PDF benchmark).

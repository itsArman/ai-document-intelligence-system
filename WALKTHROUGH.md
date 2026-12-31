# Walkthrough video

Recorded walkthrough (3–5 min, 1080p, English voiceover + captions):

**Video link:** _TODO: upload `care-guide-walkthrough.mp4` (kept out of the
repo because of size) and paste the share link here before submitting._

The recording was made from the real running system (headless-browser
screenshots of the actual dashboard states, assembled with voiceover), not
mockups. Script / scene list:

1. Title — AI-Powered Document Intelligence System, Md. Arman, repo link.
2. Easy setup — `git clone` → `START.bat` / `./start.sh`; dependencies,
   Bangla OCR and semantic embeddings install automatically; no access key.
3. Dashboard after a mixed batch (PDFs, Bangla screenshot, CSV register,
   macro spreadsheet): header shows local LLM ready (qwen2.5:1.5b),
   embeddings active, Bangla OCR ready (Tesseract ben+eng), balanced mode.
4. `/health` — LLM `active: true`, semantic backend `embeddings`,
   Bangla OCR available.
5. Multi-invoice PDF split into one record per invoice (part 2/3 shown,
   fields + confidence + line items); register spreadsheets split per row.
6. Bangla mobile-recharge screenshot: Bangla labels stay Bangla, English
   names/numbers stay in place; transaction ID `76BQY54T`, date
   2026-11-16, total 160 BDT, dynamic field মোবাইল নম্বর extracted.
7. Label-less paragraph invoice extracted live by the local LLM
   (source `llm_local`, grounding-verified); validation still flags the
   total mismatch — the LLM never overrules validation.
8. Manual-review popup: original document beside highlighted
   `TOTAL_MISMATCH` section with the math shown.
9. Fix total 999 → 220, **Fix & update**.
10. Revalidation clears the manual-review flag automatically.
11. Semantic search with real embeddings: query "automobile repair bill"
    ranks the car-service invoice first (no shared keywords).
12. Security quarantine: macro spreadsheet quarantined, never processed;
    register/multi-invoice parts listed as individual records.
13. Export all / selected to Excel, CSV or JSON (dynamic fields, item names,
    validation errors, full extracted text).
14. REST API docs (`/docs`): upload, status, results, search, corrections,
    reprocess, export.
15. Tests/evaluation: 182 tests, CI green, synthetic-labelled metrics
    stated honestly.
16. Close — repo link, clone → start → upload → review → search → export.

Notes for the reviewer: label-less invoices need the local LLM active
(Ollama + `qwen2.5:1.5b`); without it those fields stay null with a
manual-review flag by design. Semantic embeddings install by default in
easy setup (`SKIP_EMBEDDINGS=1` opts out; TF-IDF fallback is labelled).

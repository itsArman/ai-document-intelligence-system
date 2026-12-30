# Progress — Care Guide assessment (started 2026-12-30)

## Verified done
- [x] Backend FastAPI+SQLite, Tasks 1-7 (upload/process/extract/validate/API/search/UI/tests)
- [x] **103 pytest tests passing** (incl. degraded OCR variants, security,
      pagination/export/history, batch upload, large PDF, Articul8 advisory
      layer + local-LLM guardrails, all mocked)
- [x] Evaluation: 20 synthetic invoices, 20/20 success, 99.37% field accuracy
      (`evaluation/evaluation_report.json`)
- [x] Degraded-scan OCR: **13/13 variants, all 9 fields correct** — clean,
      skew 3/7/−5°, rotated 90/180°, blurred, noisy, low-contrast, dark,
      JPEG q30, low-res, blur+skew+low-contrast
      (`evaluation/ocr_robustness_report.json`)
- [x] Large PDF: 1000-page digital PDF in 0.11 s, ~8,800 pages/s, RSS ~58 MB
      (`evaluation/large_pdf_report.json`)
- [x] Multi-pass OCR (CLAHE/sharpen, deskew, threshold, denoise, rotations,
      inversion) with scored pass selection recorded in metadata
- [x] Security guard layer (1.7.0): **no access key/auth at all by
      design** (reviewer zero-credential run; auth/TLS are deployment
      additions, see SECURITY.md); upload quarantine (zip-bomb/macro/
      active-PDF/image-bomb), host validation, strict CSP/headers, CORS
      allow-list, rate limit, size/timeout caps, CSV formula escaping,
      audit log, secret scan + pip-audit/npm-audit in CI. pip-audit
      locally: 1 known Pillow CVE-2026-137940 (ImageMath, unused here, no
      fix released; ignored in CI with justification). npm audit could
      not run on this host (registry policy 403); CI runs it.
- [x] Lightweight modes (1.9.0): PERFORMANCE_MODE light/balanced/max
      (default balanced), OCR serialised + lazy engine + summary polling;
      profiled 20 images: idle 165->52 MB, peak 1433->~780 MB,
      18.3->33.5 docs/min; degraded 13/13 and Bangla merge unchanged
- [x] Line-item names (1.8.0): pipe, `x qty @ price = amount`, plain
      table rows, English/Bangla header blocks, spreadsheet item tables;
      dataset sample exact-name rate 2.5% -> 77.8% (digital/spreadsheet
      100%, degraded OCR partial); export `item_names` column
- [x] DB indexes + invoice_number migration; processing history verified
- [x] Frontend dashboard (stats, filters, badges, confidence/source,
      correction, history, export, responsive/a11y basics); build passes
- [x] Live API smoke: degraded scan + scanned skewed PDF + XLSX completed,
      duplicate flagged, semantic search + CSV export verified
- [x] Ruff lint + format clean; pinned dependencies; `.env.example`;
      sample pack incl. degraded scans; README/architecture/ERD/sequence/
      AI disclosure/CHANGELOG
- [x] Articul8 Bivia advisory layer (choice API only): routing second
      opinion, document-type, advisory total-candidate pick; rules
      authoritative, AI can only raise manual review; feature summaries
      only (privacy), timeout/circuit-breaker/graceful disabled; persisted
      + UI panel + `/stats` agreement rate
- [x] Live synthetic Bivia check 6/6 sensible (clean AUTO_APPROVE p=0.992,
      mismatch/missing/duplicate MANUAL_REVIEW, receipt RECEIPT, candidate
      matches) — `evaluation/articul8_decision_report.json`; project calls
      live only with candidate's `ARTICUL8_API_KEY` env (not in repo)
- [x] Free local LLM fallback (Ollama `qwen2.5:1.5b` 986 MB, CPU, grounded-
      only, never overwrites rules, conflict -> review, off by default);
      live-verified: synthetic free-form set 35.42% -> **95.83%** field
      accuracy, ~7.6-9.3 s/doc after 38 s model load
      (`evaluation/llm_fallback_report.json`)

- [x] Bangla OCR (Tesseract ben+eng optional pass) + Bangla labels/digits;
      synthetic Bangla scans 92.86% field accuracy
      (`evaluation/bangla_ocr_report.json`); Latin invoice no. on Bangla
      scans can misread (review-flagged)
- [x] Extra invoice fields + extra_fields; discount/shipping/balance math
- [x] 2000 files/upload, streaming to disk, parallel workers, OCR fast
      path; mixed 100-file benchmark 17.4 -> 43.9 docs/min on dev host;
      degraded robustness still 13/13
- [x] Export ALL documents one streamed CSV/JSON incl. extracted_text, BOM
- [x] Manual-review popup with original preview + problem sections,
      in-place fix auto-clears flag; original-file endpoint
- [x] Tests 55 -> 62 passing; frontend build passes; ruff clean
- [x] Easy setup mode: clone -> START.bat/./start.sh -> installs +
      starts + opens dashboard (run.py launcher, Python 3.12 detection,
      npm.cmd, Tesseract check, fast re-runs); verified from fresh copy
- [x] Dashboard detail panel keyed by ID above table + Load more (70 tests)
- [x] Selection export (checkboxes, Export selected CSV/JSON, ?ids= cap
      5000) + Bangla OCR auto-setup (winget install on Windows, ben+eng
      traineddata download to project tessdata/, health reason); verified
      on dev host: real ben+eng download + Bangla sample OCR via project
      tessdata. Windows winget/UAC path untested on a real Windows PC.

- [x] Bangla/English position merge + recharge labels + dynamic fields
      (add/remove, union-column export) + clear-all/delete-selected;
      synthetic recharge sample extracts correctly, degraded 13/13,
      Bangla eval 92.86% (supplier conjunct misread in 3/6 variants).

## Provided but untested (honest)
- [ ] Docker + docker-compose (no Docker on dev host; YAML validated)
- [ ] GitHub CI workflow (YAML validated; not run on GitHub, no push made)
- [ ] Frontend screenshot check (no browser on dev host; build passes)

## Remaining submission steps (not code)
- [ ] Walkthrough video recording
- [ ] Updated CV + portfolio pack
- [ ] Two references (academic + professional, official emails) — from candidate, never invented
- [ ] GitHub repo push (needs candidate account/permission)
- [ ] Form submit (target 3 Jan 2027, deadline 5 days from 30 Dec email)

Note: all evaluation data is synthetic; real-world scan accuracy (handwriting,
severe damage) is unmeasured and not claimed. Not 100% — see README limitations.

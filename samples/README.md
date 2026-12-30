# Sample data (all synthetic — generated, not real invoices)

Ground truth: the PDF/XLSX/CSV samples are invoice `INV-SMOKE-1` (Smoke
Traders → Test Co, total 55.00 USD); the image/degraded samples are invoice
`INV-2026-001` / `INV-SCAN-2026-007` (Dhaka Traders Ltd → Care Home Services,
subtotal 200.00, tax 20.00, total 220.00 USD, two line items Widget A/B).

| File | What it shows |
|---|---|
| `sample-invoice.pdf` | Digital-text PDF invoice |
| `sample-invoice.xlsx` | Excel invoice (label/value rows) |
| `sample-invoice.csv` | CSV invoice |
| `sample-invoice-scan.png` | Clean scanned-style invoice image (OCR) |
| `sample-scan.png` | Partial invoice image — flagged MANUAL_REVIEW_REQUIRED by design |
| `degraded/clean.png` | Degraded-set baseline |
| `degraded/skew-7deg.png` | Crooked scan, 7° skew |
| `degraded/rotated-90.png` | Sideways scan |
| `degraded/blurred.png` | Blurred scan |
| `degraded/noisy.png` | Noisy scan (Gaussian + salt-and-pepper) |
| `degraded/low-contrast.png` | Faded / low-contrast scan |
| `degraded/low-res.png` | Small / low-resolution scan |
| `degraded/blur-skew-lowcontrast.png` | Combined degradation |

The degraded images are generated deterministically by
`evaluation/ocr_robustness.py` (seed 42); measured per-variant results are in
`evaluation/ocr_robustness_report.json`.

Binary sample files may be absent in a fresh GitHub clone; regenerate them
with `python samples/generate_samples.py` (uses the pinned backend deps).
| `sample-invoice-bangla.png` | Bangla invoice scan (needs Tesseract ben for OCR) |
| `sample-invoice-bangla-skew.png` | Bangla scan, 5° skew |
| `sample-invoice-bangla-blurred.png` | Bangla scan, blurred |
| `sample-bangla-recharge.png` | Bangla recharge-success screenshot (coloured header, label/value rows; total ৳160, txn 76BQY54T) |

"""Large scanned-PDF benchmark: page-wise parallel OCR vs serial.

Generates a synthetic N-page scanned PDF (image-only pages), processes it
with OCR_CONCURRENCY=1 and =2 (balanced default) in subprocesses, and
writes evaluation/scanned_pdf_report.json. The 1000-page figure is an
honest linear extrapolation from the measured per-page time, labelled
as such — not a measured 1000-page run.
"""

import io
import json
import os
import subprocess
import sys
import time

PAGES = int(os.getenv("BENCH_PAGES", "20"))


def make_scanned_pdf(pages: int) -> bytes:
    import pymupdf
    from PIL import Image, ImageDraw

    doc = pymupdf.open()
    for n in range(1, pages + 1):
        text = (
            f"Invoice\nInvoice Number: INV-SCAN-{n}\nDate: 2026-01-15\n"
            f"Supplier: Scan Seller {n} Ltd\nCustomer: Buyer {n}\n"
            f"Subtotal: {100 * n - 10:.2f}\nTax: 10.00\nTotal: {100 * n:.2f}\nCurrency: USD"
        )
        im = Image.new("RGB", (900, 450), "white")
        ImageDraw.Draw(im).text((30, 30), text, fill="black")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        page = doc.new_page(width=900, height=450)
        page.insert_image(page.rect, stream=buf.getvalue())
    return doc.tobytes()


def run_once(concurrency: int, pdf_path: str) -> dict:
    code = (
        "import sys, time, json;"
        "sys.path.insert(0, 'backend');"
        "from app.processing import process_document_parts;"
        f"data = open({pdf_path!r}, 'rb').read();"
        "t = time.monotonic();"
        "parts = process_document_parts('scanned.pdf', data);"
        "print(json.dumps({'seconds': round(time.monotonic() - t, 2),"
        " 'parts': len(parts),"
        " 'failed_pages': parts[0]['meta'].get('failed_pages')}))"
    )
    env = {**os.environ, "OCR_CONCURRENCY": str(concurrency), "LLM_MODE": "off"}
    started = time.monotonic()
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1800
    )
    wall = round(time.monotonic() - started, 2)
    result = json.loads(out.stdout.strip().splitlines()[-1])
    result.update(ocr_concurrency=concurrency, wall_seconds_incl_startup=wall)
    return result


def main() -> int:
    pdf = make_scanned_pdf(PAGES)
    path = "/tmp/scanned_bench.pdf"
    with open(path, "wb") as fh:
        fh.write(pdf)
    runs = [run_once(1, path), run_once(2, path)]
    per_page = runs[-1]["seconds"] / PAGES
    report = {
        "dataset": f"synthetic {PAGES}-page scanned (image-only) PDF, one invoice/page",
        "pages": PAGES,
        "pdf_bytes": len(pdf),
        "runs": runs,
        "speedup_parallel_vs_serial": round(runs[0]["seconds"] / runs[1]["seconds"], 2),
        "extrapolation_1000_pages_minutes": round(per_page * 1000 / 60, 1),
        "extrapolation_note": (
            "Linear extrapolation from measured per-page OCR time at "
            "OCR_CONCURRENCY=2; a real 1000-page scanned run was not measured. "
            "Progress (pages_done/total, failed_pages) is persisted during "
            "processing and failed pages retry via reprocess + page cache."
        ),
    }
    out = os.path.join(os.path.dirname(__file__), "scanned_pdf_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

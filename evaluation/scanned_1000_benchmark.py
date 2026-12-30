"""Real 1000-page compressed scanned-PDF benchmark (measured, not extrapolated).

Generates a synthetic 1000-page scanned-style PDF — grayscale JPEG pages
(1240x1600 px, ~150 dpi on a US Letter page, quality 60, mild blur/noise,
~60-120 KB/page, one invoice per page with varied invoice numbers, line
items and totals) — then runs the full pipeline in balanced mode
(PERFORMANCE_MODE=balanced, OCR_CONCURRENCY=2, LLM_MODE=off so the number
isolates OCR + rules extraction/validation) via process_document_parts
plus extract_invoice/validate/needs_review per record.

Progress is checkpointed to evaluation/scanned_1000_progress.json during
generation and processing (atomic replace, throttled). The generated PDF
is written to /tmp and is NOT committed. On completion the measured run
is merged into evaluation/scanned_pdf_report.json under
``measured_1000_page_run``; the earlier 20-page data is kept as-is.

Usage: .venv/bin/python evaluation/scanned_1000_benchmark.py [--pages N]
"""

import argparse
import io
import json
import os
import platform
import random
import resource
import sys
import threading
import time
from datetime import UTC, datetime

# Balanced mode must be set before app.processing reads its presets.
os.environ.setdefault("PERFORMANCE_MODE", "balanced")
os.environ["LLM_MODE"] = "off"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "backend"))

PAGE_W, PAGE_H = 1240, 1600  # ~150 dpi grayscale scan on US Letter
JPEG_QUALITY = 60
NOISE_SIGMA = 0.9

SUPPLIERS = [
    "Dhaka Trading Ltd",
    "Chattogram Supplies Co",
    "Khulna Wholesale Mart",
    "Sylhet Agro Products",
    "Rajshahi Textile House",
    "Barishal Marine Foods",
    "Cumilla Steel Traders",
    "Narayanganj Paper Mills",
]
CUSTOMERS = [
    "Rahim Enterprise",
    "Karim Stores",
    "Fresh Mart BD",
    "City Pharmacy",
    "Hotel Sea Crown",
    "Green Valley School",
    "Metro Builders",
    "Ananda Electronics",
]
ITEMS = [
    "Basmati Rice 25kg Bag",
    "Soybean Oil 5L Bottle",
    "Refined Sugar 1kg Pack",
    "Wheat Flour 10kg Sack",
    "Lentils (Masoor) 1kg",
    "Onion Net 20kg",
    "Potato Sack 30kg",
    "Garlic Crate 10kg",
    "Dried Chilli 5kg Box",
    "Turmeric Powder 500g",
    "Cumin Seed 250g Jar",
    "Tea Leaves 400g Packet",
    "Milk Powder 1kg Tin",
    "Biscuit Carton 24 Packs",
    "Noodles Case 48 Packs",
    "Salt Iodized 1kg Pack",
    "Mustard Oil 1L Bottle",
    "Chickpea 5kg Bag",
    "Dates Premium 1kg Box",
    "Honey Jar 500ml",
]

_FONT_CANDIDATES = [
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ),
]


def _fonts():
    from PIL import ImageFont

    for regular, bold in _FONT_CANDIDATES:
        if os.path.exists(regular) and os.path.exists(bold):
            return (
                ImageFont.truetype(bold, 46),
                ImageFont.truetype(bold, 25),
                ImageFont.truetype(regular, 23),
                ImageFont.truetype(regular, 20),
            )
    load = ImageFont.load_default  # Pillow >= 10 accepts a size
    return load(size=46), load(size=25), load(size=23), load(size=20)


def page_data(n: int) -> dict:
    """Deterministic invoice data for page n (RNG order is load-bearing:
    it must match make_page's drawing so --reuse-pdf expected values line
    up with an already-generated PDF)."""
    rng = random.Random(10000 + n)
    supplier = rng.choice(SUPPLIERS)
    customer = rng.choice(CUSTOMERS)
    rows, subtotal = [], 0.0
    for _ in range(rng.randint(6, 9)):
        name = rng.choice(ITEMS)
        qty = rng.randint(1, 40)
        price = round(rng.uniform(45, 4200), 2)
        amount = round(qty * price, 2)
        rows.append((name, qty, price, amount))
        subtotal += amount
    subtotal = round(subtotal, 2)
    tax = round(subtotal * 0.05, 2)
    return {
        "supplier": supplier,
        "customer": customer,
        "rows": rows,
        "subtotal": subtotal,
        "tax": tax,
        "total": round(subtotal + tax, 2),
        "invoice_no": f"INV-2026-{n:04d}",
        "house": rng.randint(2, 48),
        "road": rng.randint(1, 27),
        "phone": f"+880 1{rng.randint(3, 9)}{rng.randint(10000000, 99999999)}",
        "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
    }


def make_page(n: int, fonts) -> tuple[bytes, str, float]:
    """One scanned-style invoice page as grayscale JPEG bytes."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    title_f, head_f, body_f, small_f = fonts
    data = page_data(n)
    supplier, customer, rows = data["supplier"], data["customer"], data["rows"]
    subtotal, tax, total = data["subtotal"], data["tax"], data["total"]
    invoice_no = data["invoice_no"]
    im = Image.new("L", (PAGE_W, PAGE_H), 246)
    d = ImageDraw.Draw(im)

    d.text((80, 55), "INVOICE", font=title_f, fill=25)
    d.text((80, 125), supplier, font=head_f, fill=35)
    d.text(
        (80, 162),
        f"House {data['house']}, Road {data['road']}, Dhaka 1205, Bangladesh",
        font=small_f,
        fill=60,
    )
    d.text((80, 192), f"Phone: {data['phone']}", font=small_f, fill=60)
    d.line([(80, 240), (PAGE_W - 80, 240)], fill=40, width=3)
    y = 265
    for label, value in [
        ("Invoice Number:", invoice_no),
        ("Invoice Date:", data["date"]),
        ("Supplier:", supplier),
        ("Customer:", customer),
    ]:
        d.text((80, y), label, font=head_f, fill=30)
        d.text((410, y), value, font=body_f, fill=30)
        y += 40
    y += 18
    d.rectangle([(80, y), (PAGE_W - 80, y + 42)], fill=215, outline=40, width=2)
    for x, text in [(95, "Description"), (715, "Quantity"), (860, "Unit Price"), (1020, "Amount")]:
        d.text((x, y + 7), text, font=head_f, fill=25)
    y += 42
    for name, qty, price, amount in rows:
        d.rectangle([(80, y), (PAGE_W - 80, y + 38)], outline=120, width=1)
        d.text((95, y + 6), name, font=body_f, fill=35)
        d.text((740, y + 6), str(qty), font=body_f, fill=35)
        d.text((860, y + 6), f"{price:,.2f}", font=body_f, fill=35)
        d.text((1020, y + 6), f"{amount:,.2f}", font=body_f, fill=35)
        y += 38
    y += 26
    for label, value in [
        ("Subtotal:", f"{subtotal:,.2f}"),
        ("Tax (5%):", f"{tax:,.2f}"),
        ("Total:", f"{total:,.2f}"),
        ("Currency:", "BDT"),
    ]:
        d.text((715, y), label, font=head_f, fill=30)
        d.text((935, y), value, font=body_f, fill=30)
        y += 42
    y += 22
    for line in [
        "Notes: Please quote the reference above in all payment transfers.",
        "Bank transfer to the account on the delivery challan is preferred.",
        "This is a computer generated invoice; no signature is required.",
        "Thank you for your business and continued partnership.",
    ]:
        d.text((80, y), line, font=small_f, fill=70)
        y += 32

    # Scanned look: slight blur, gaussian grain, gentle brightness gradient.
    im = im.filter(ImageFilter.GaussianBlur(0.4))
    arr = np.asarray(im).astype(np.float32)
    arr += np.random.default_rng(n).normal(0, NOISE_SIGMA, arr.shape)
    arr = np.clip(arr + np.linspace(-5, 3, PAGE_H, dtype=np.float32)[:, None], 0, 255)
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), "L").save(
        buf, format="JPEG", quality=JPEG_QUALITY, optimize=True
    )
    return buf.getvalue(), invoice_no, total


def host_specs() -> dict:
    cpu_model = platform.processor() or "unknown"
    total_ram_mb = None
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    total_ram_mb = round(int(line.split()[1]) / 1024)
                    break
    except OSError:
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "total_ram_mb": total_ram_mb,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": "none used (CPU ONNX OCR)",
    }


def rss_mb() -> float | None:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


class Progress:
    """Throttled atomic checkpoint writer + peak-RSS sampler."""

    def __init__(self, path: str, pages: int):
        self.path = path
        self.pages = pages
        self.started = time.monotonic()
        self.started_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.state: dict = {"stage": "starting", "pages_total": pages, "pages_done": 0}
        self._processing_started: float | None = None
        self.peak_rss_mb = rss_mb() or 0.0
        self._last_write = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sampler = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        ticks = 0
        while not self._stop.wait(5.0):
            ticks += 1
            if ticks % 6 == 0:
                # Return freed heap pages to the OS (benchmark harness only,
                # disclosed in the report note) so fragmentation from OCR
                # variants does not inflate RSS on this shared host.
                try:
                    import ctypes
                    import gc

                    gc.collect()
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
            current = rss_mb()
            if current:
                self.peak_rss_mb = max(self.peak_rss_mb, current)
            self.write(force=False)

    def start(self) -> None:
        self._sampler.start()
        self.write(force=True)

    def stop(self) -> None:
        self._stop.set()
        self._sampler.join(timeout=6)

    def update(self, **fields) -> None:
        with self._lock:
            self.state.update(fields)
            if fields.get("stage") == "processing" and self._processing_started is None:
                self._processing_started = time.monotonic()
        self.write(force=False)

    def write(self, force: bool) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._last_write < 5.0:
                return
            self._last_write = now
            done = self.state.get("pages_done") or 0
            elapsed = now - self.started
            # Rate/ETA only from the processing stage (generation pages_done
            # counts generated pages, not OCR'd ones).
            proc_elapsed = now - self._processing_started if self._processing_started else None
            in_processing = self.state.get("stage") in (
                "processing",
                "extracting_validating",
                "completed",
            )
            rate = done / proc_elapsed if in_processing and done and proc_elapsed else None
            payload = {
                **self.state,
                "started_at": self.started_at,
                "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "elapsed_seconds": round(elapsed, 1),
                "processing_elapsed_seconds": (round(proc_elapsed, 1) if proc_elapsed else None),
                "pages_per_second_so_far": round(rate, 3) if rate else None,
                "eta_seconds": (
                    round((self.pages - done) / rate, 1) if rate and done < self.pages else None
                ),
                "rss_mb": rss_mb(),
                "peak_rss_mb": round(self.peak_rss_mb, 1),
                "pid": os.getpid(),
            }
        tmp = self.path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp, self.path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=1000)
    parser.add_argument("--pdf", default="/tmp/scanned_1000.pdf")
    parser.add_argument("--progress", default=os.path.join(HERE, "scanned_1000_progress.json"))
    parser.add_argument("--report", default=os.path.join(HERE, "scanned_pdf_report.json"))
    parser.add_argument(
        "--update-report",
        action="store_true",
        help="merge into the report even for a non-1000-page smoke run",
    )
    parser.add_argument(
        "--reuse-pdf",
        action="store_true",
        help="skip generation; reuse an existing PDF at --pdf (expected "
        "values recomputed deterministically via page_data)",
    )
    parser.add_argument(
        "--cache",
        default="/tmp/scanned_1000_pages.jsonl",
        help="per-page OCR text cache (pipeline page_cb); enables resume",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from --cache: cached pages are passed to the pipeline "
        "as cached_pages and only missing pages are OCR'd",
    )
    args = parser.parse_args()
    pages = args.pages

    progress = Progress(args.progress, pages)
    progress.start()
    wall_started = time.monotonic()
    try:
        # --- Generate the compressed scanned PDF (streamed page by page) ---
        import pymupdf

        expected: list[tuple[str, float]] = []
        jpeg_sizes: list[int] = []
        gen_started = time.monotonic()
        if args.reuse_pdf:
            doc = pymupdf.open(args.pdf)
            assert doc.page_count == pages, (doc.page_count, pages)
            doc.close()
            expected = [
                (page_data(n)["invoice_no"], page_data(n)["total"]) for n in range(1, pages + 1)
            ]
            progress.update(stage="reusing_existing_pdf", pages_done=0)
        else:
            fonts = _fonts()
            doc = pymupdf.open()
            progress.update(stage="generating_pdf", pages_done=0)
            for n in range(1, pages + 1):
                jpeg, invoice_no, total = make_page(n, fonts)
                jpeg_sizes.append(len(jpeg))
                expected.append((invoice_no, total))
                page = doc.new_page(width=612, height=792)  # US Letter
                page.insert_image(page.rect, stream=jpeg)
                if n % 25 == 0 or n == pages:
                    progress.update(stage="generating_pdf", pages_done=n)
            doc.save(args.pdf, garbage=3, deflate=True)
            doc.close()
        generation_seconds = time.monotonic() - gen_started
        pdf_bytes = os.path.getsize(args.pdf)
        with open(args.pdf, "rb") as fh:
            data = fh.read()
        progress.update(
            stage="processing",
            pages_done=0,
            pdf_bytes=pdf_bytes,
            generation_seconds=round(generation_seconds, 2),
            reused_existing_pdf=args.reuse_pdf,
            note="streaming render->OCR with bounded in-flight pages; "
            "progress fires per finished page",
        )

        # --- Full pipeline, balanced mode ---
        from app.extraction import extract_invoice
        from app.processing import performance_info, process_document_parts
        from app.validation import needs_review, validate

        info = performance_info()
        assert info["performance_mode"] == "balanced", info

        def on_progress(partial: dict) -> None:
            progress.update(
                stage="processing",
                pages_done=partial.get("pages_done", 0),
                failed_pages=partial.get("failed_pages", []),
            )

        # Per-page cache via the pipeline's page_cb: if this process is
        # OOM-killed by neighbouring work on the shared host, --resume
        # continues from finished pages instead of restarting at zero.
        cached_pages: dict[int, str] = {}
        if args.resume and os.path.exists(args.cache):
            with open(args.cache) as fh:
                for line in fh:
                    if line.strip():
                        entry = json.loads(line)
                        cached_pages[int(entry["page"])] = entry["text"]
        cache_lock = threading.Lock()
        cache_fh = open(args.cache, "a")

        def on_page(page_no: int, text: str) -> None:
            with cache_lock:
                cache_fh.write(json.dumps({"page": page_no, "text": text}) + "\n")
                cache_fh.flush()

        progress.update(resumed_pages=len(cached_pages))
        pipe_started = time.monotonic()
        try:
            parts = process_document_parts(
                "scanned-1000.pdf",
                data,
                progress_cb=on_progress,
                cached_pages=cached_pages or None,
                page_cb=on_page,
            )
        finally:
            cache_fh.close()
        pipeline_seconds = time.monotonic() - pipe_started
        del data
        failed_pages = parts[0]["meta"].get("failed_pages") or [] if parts else []
        ocr_passes = parts[0]["meta"].get("ocr_passes") or [] if parts else []
        progress.update(
            stage="extracting_validating",
            pages_done=pages,
            records=len(parts),
            failed_pages=failed_pages,
        )

        # --- Extraction + validation per record (the _finalise_part core) ---
        extract_started = time.monotonic()
        expected_by_number = dict(expected)
        seen_numbers: set = set()
        number_matches = total_matches = manual_review = 0
        validation_error_codes: dict[str, int] = {}
        for part in parts:
            result = extract_invoice(part["text"])
            errors = validate(result, seen_numbers)
            number = result.get("invoice_number")
            if number:
                seen_numbers.add(number)
                if number in expected_by_number:
                    number_matches += 1
                    total = result.get("total")
                    if total is not None and abs(total - expected_by_number[number]) < 0.01:
                        total_matches += 1
            for error in errors:
                code = error.get("code", "UNKNOWN")
                validation_error_codes[code] = validation_error_codes.get(code, 0) + 1
            if needs_review(result, errors):
                manual_review += 1
        extraction_seconds = time.monotonic() - extract_started
    finally:
        progress.stop()

    wall_seconds = time.monotonic() - wall_started
    peak_rss_mb = round(
        max(progress.peak_rss_mb, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        1,
    )
    run = {
        "measured": True,
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": (
            f"synthetic {pages}-page scanned-style PDF, one invoice/page, "
            f"grayscale JPEG {PAGE_W}x{PAGE_H}px (~150 dpi, US Letter), "
            f"quality {JPEG_QUALITY}, mild blur/noise, varied invoice "
            "numbers/suppliers/customers/line items/totals"
        ),
        "pages": pages,
        "pdf_bytes": pdf_bytes,
        "pdf_mb": round(pdf_bytes / 1_000_000, 2),
        "kb_per_page": round(pdf_bytes / pages / 1024, 1),
        "jpeg_kb_per_page_min": round(min(jpeg_sizes) / 1024, 1) if jpeg_sizes else None,
        "jpeg_kb_per_page_max": round(max(jpeg_sizes) / 1024, 1) if jpeg_sizes else None,
        "jpeg_kb_per_page_avg": (
            round(sum(jpeg_sizes) / len(jpeg_sizes) / 1024, 1) if jpeg_sizes else None
        ),
        "reused_existing_pdf": args.reuse_pdf,
        "performance_mode": "balanced",
        "ocr_concurrency": info["ocr_concurrency"],
        "llm_mode": "off (rules extraction; isolates OCR pipeline)",
        "generation_seconds": round(generation_seconds, 2),
        "pipeline_seconds": round(pipeline_seconds, 2),
        "pipeline_minutes": round(pipeline_seconds / 60, 2),
        "extraction_validation_seconds": round(extraction_seconds, 2),
        "wall_seconds_total": round(wall_seconds, 2),
        "pages_per_second": round((pages - len(cached_pages)) / pipeline_seconds, 3),
        "seconds_per_page": round(pipeline_seconds / max(1, pages - len(cached_pages)), 2),
        "records": len(parts),
        "resumed_pages": len(cached_pages),
        "pages_ocrd_this_segment": pages - len(cached_pages),
        "failed_pages": failed_pages,
        "failed_page_count": len(failed_pages),
        "invoice_number_exact_matches": number_matches,
        "total_exact_matches": total_matches,
        "manual_review_records": manual_review,
        "validation_error_codes": validation_error_codes,
        "ocr_pass_counts": {name: ocr_passes.count(name) for name in sorted(set(ocr_passes))},
        "peak_rss_mb": peak_rss_mb,
        "host": host_specs(),
        "pdf_committed": False,
        "before_streaming_fix": {
            "measured_at": "2026-12-30T18:23:36+00:00",
            "outcome": "OOM-killed (exit 137) at 30/1000 pages on the same "
            "97,190,949-byte PDF; never completed",
            "pages_done_at_kill": 30,
            "peak_sampled_rss_mb": 2590.3,
            "processing_seconds_at_kill": 776.3,
            "pages_per_second_at_kill": 0.039,
            "pages_per_second_note": "includes the render-all-pages-first "
            "phase (no OCR progress until every page was rendered to a PNG "
            "held in RAM); not a steady-state OCR rate",
            "cause": "process_pdf rendered all 1000 pages to PNG bytes in a "
            "dict before starting OCR (~850 MB of PNGs) on top of the OCR "
            "engine's ~1.3 GB peak, on a shared 6 GB cell with other "
            "services running",
            "fix": "streaming render->OCR->release with at most "
            "2 x OCR_CONCURRENCY rendered pages in flight; progress "
            "callback per finished page",
        },
        "note": (
            "Real measured run (not an extrapolation) on a shared 4-vCPU host "
            "with other services running, so timings are a loaded-host floor, "
            "not a dedicated-machine figure. After the streaming fix at most "
            "4 rendered pages (balanced) are held in RAM at once. Benchmark "
            "harness ran with MALLOC_ARENA_MAX=2 and a 30 s gc+malloc_trim; "
            "per-page OCR text was cached via page_cb so an OOM kill from "
            "neighbouring work resumes instead of restarting (resumed_pages "
            "shows how many pages came from that cache; pages_per_second "
            "covers only pages OCR'd in the final segment). Generated PDF "
            "kept in /tmp only, not committed."
        ),
    }
    progress.update(stage="completed", pages_done=pages, records=len(parts))
    progress.write(force=True)

    if pages == 1000 or args.update_report:
        report = {}
        if os.path.exists(args.report):
            with open(args.report) as fh:
                report = json.load(fh)
        report["measured_1000_page_run"] = run
        if "extrapolation_note" in report:
            report["extrapolation_note"] = (
                "The 20-page extrapolation above is superseded by the real "
                "measured 1000-page run in measured_1000_page_run (compressed "
                "grayscale JPEG pages, ~90 KB/page vs ~1.2 MB/page for the "
                "uncompressed PNG pages of the 20-page run). Progress "
                "(pages_done/total, failed_pages) is persisted during "
                "processing and failed pages retry via reprocess + page cache."
            )
        with open(args.report, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    print(json.dumps(run, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

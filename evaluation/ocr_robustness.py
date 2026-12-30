"""Degraded-scan OCR robustness evaluation (synthetic, ground truth by construction).

Generates labelled invoice images in degraded variants (skew, rotation, blur,
noise, low contrast, dark, JPEG, low-res, combined), runs each through the real
pipeline (process_document + extract_invoice) and reports per-variant field
accuracy. Failures are reported, not hidden. No invented metrics.
"""

import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.extraction import extract_invoice
from app.processing import ProcessingError, process_document

LINES = [
    "INVOICE",
    "Invoice Number: INV-2026-001",
    "Invoice Date: 2026-12-15",
    "Supplier: Dhaka Traders Ltd",
    "Customer: Care Home Services",
    "Currency: USD",
    "Widget A | 2 | 50.00 | 100.00",
    "Widget B | 1 | 100.00 | 100.00",
    "Subtotal: 200.00",
    "Tax: 20.00",
    "Total: 220.00",
]
GROUND_TRUTH = {
    "invoice_number": "INV-2026-001",
    "invoice_date": "2026-12-15",
    "supplier_name": "Dhaka Traders Ltd",
    "customer_name": "Care Home Services",
    "subtotal": 200.0,
    "tax": 20.0,
    "total": 220.0,
    "currency": "USD",
    "line_items_count": 2,
}


def base_image():
    from PIL import Image, ImageDraw, ImageFont

    font = None
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        try:
            font = ImageFont.truetype(path, 34)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default(size=32)
    img = Image.new("RGB", (1240, 900), "white")
    d = ImageDraw.Draw(img)
    y = 60
    for ln in LINES:
        d.text((80, y), ln, fill="black", font=font)
        y += 68
    return img


def _bytes(img, fmt="PNG", **kw):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def make_variants():
    """name -> (filename, bytes). Deterministic (seeded noise)."""
    import numpy as np
    from PIL import Image, ImageEnhance, ImageFilter

    base = base_image()
    rng = np.random.default_rng(42)
    variants = {}
    variants["clean"] = ("clean.png", _bytes(base))
    variants["skew_3deg"] = ("skew3.png", _bytes(base.rotate(3, expand=True, fillcolor="white")))
    variants["skew_7deg"] = ("skew7.png", _bytes(base.rotate(7, expand=True, fillcolor="white")))
    variants["skew_neg5deg"] = (
        "skewn5.png",
        _bytes(base.rotate(-5, expand=True, fillcolor="white")),
    )
    variants["rotated_90"] = ("rot90.png", _bytes(base.rotate(90, expand=True, fillcolor="white")))
    variants["rotated_180"] = (
        "rot180.png",
        _bytes(base.rotate(180, expand=True, fillcolor="white")),
    )
    variants["blurred"] = ("blur.png", _bytes(base.filter(ImageFilter.GaussianBlur(radius=2.2))))
    arr = np.asarray(base).astype(np.int16)
    noisy = np.clip(arr + rng.normal(0, 28, arr.shape), 0, 255).astype("uint8")
    sp = rng.random(noisy.shape[:2])
    noisy[sp < 0.01] = 0
    noisy[sp > 0.99] = 255
    variants["noisy"] = ("noisy.png", _bytes(Image.fromarray(noisy)))
    low = Image.blend(base, Image.new("RGB", base.size, "white"), 0.62)
    variants["low_contrast"] = ("lowcontrast.png", _bytes(low))
    variants["dark"] = ("dark.png", _bytes(ImageEnhance.Brightness(base).enhance(0.42)))
    variants["jpeg_q30"] = ("jpeg.jpg", _bytes(base, "JPEG", quality=30))
    small = base.resize((int(base.width * 0.35), int(base.height * 0.35)), Image.LANCZOS)
    variants["low_res"] = ("lowres.png", _bytes(small))
    combo = base.rotate(5, expand=True, fillcolor="white").filter(
        ImageFilter.GaussianBlur(radius=1.8)
    )
    combo = ImageEnhance.Contrast(combo).enhance(0.65)
    variants["blur_skew_lowcontrast"] = ("combo.png", _bytes(combo))
    return variants


def score_fields(result):
    fields = {}
    for k, exp in GROUND_TRUTH.items():
        got = len(result.get("line_items") or []) if k == "line_items_count" else result.get(k)
        ok = (
            abs(got - exp) < 0.01
            if isinstance(exp, float) and isinstance(got, (int, float))
            else got == exp
        )
        fields[k] = {"expected": exp, "got": got, "correct": bool(ok)}
    return fields


def main():
    results = {}
    for name, (fname, data) in make_variants().items():
        t0 = time.time()
        try:
            text, meta = process_document(fname, data)
            result = extract_invoice(text)
            fields = score_fields(result)
            correct = sum(1 for f in fields.values() if f["correct"])
            results[name] = {
                "status": "completed",
                "seconds": round(time.time() - t0, 2),
                "fields_correct": f"{correct}/{len(fields)}",
                "all_fields_correct": correct == len(fields),
                "ocr_meta": {
                    k: meta.get(k)
                    for k in ("method", "ocr_engine", "ocr_pass", "ocr_passes_tried")
                    if k in meta
                },
                "fields": fields,
                "extracted_text_preview": text[:400],
            }
        except ProcessingError as e:
            results[name] = {
                "status": "failed",
                "error": str(e),
                "seconds": round(time.time() - t0, 2),
                "fields_correct": f"0/{len(GROUND_TRUTH)}",
                "all_fields_correct": False,
            }
        r = results[name]
        print(
            f"{name:26s} {r['status']:9s} fields {r['fields_correct']}  {r['seconds']}s"
            + (
                f"  pass={r.get('ocr_meta', {}).get('ocr_pass')}"
                if r["status"] == "completed"
                else f"  {r.get('error', '')}"
            )
        )
    passed = sum(1 for r in results.values() if r["all_fields_correct"])
    report = {
        "dataset": "synthetic degraded invoice images generated by evaluation/ocr_robustness.py seed=42 (NOT real scans)",
        "ground_truth": GROUND_TRUTH,
        "variants": len(results),
        "variants_all_fields_correct": passed,
        "results": results,
    }
    out = os.path.join(os.path.dirname(__file__), "ocr_robustness_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n{passed}/{len(results)} variants with ALL fields correct -> {out}")


if __name__ == "__main__":
    main()

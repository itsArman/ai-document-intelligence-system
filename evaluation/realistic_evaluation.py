"""Realistic-style invoice test: mobile-photo simulations, synthetic data.

Generates 5 invoices with ground truth, applies photo-like degradations
(perspective warp, shadow gradient, glare spot, crumple noise, low light),
runs the real OCR+extraction pipeline, and writes realistic_report.json.
Images are generated in a temp dir and NOT committed (they look like
private documents even though every value is invented).
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
os.environ.setdefault("EMBEDDINGS", "off")

import numpy as np  # noqa: E402
from app.extraction import extract_invoice  # noqa: E402
from app.processing import process_document  # noqa: E402
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

CASES = [
    (
        "photo_perspective",
        "INV-2026-101",
        "2026-12-05",
        "Dhaka Traders Ltd",
        "Care Home Services",
        200.00,
        20.00,
        220.00,
    ),
    (
        "photo_shadow",
        "INV-2026-102",
        "2026-12-06",
        "City Motors",
        "Rahim Uddin",
        5000.00,
        750.00,
        5750.00,
    ),
    (
        "photo_glare",
        "INV-2026-103",
        "2026-12-07",
        "Agro Foods Ltd",
        "Hotel Green",
        9000.00,
        450.00,
        9450.00,
    ),
    (
        "photo_crumple",
        "INV-2026-104",
        "2026-12-08",
        "Tech Supply BD",
        "Office Point",
        12500.00,
        1875.00,
        14375.00,
    ),
    (
        "photo_lowlight",
        "INV-2026-105",
        "2026-12-09",
        "Paper House",
        "School Corner",
        3400.00,
        170.00,
        3570.00,
    ),
]
FIELDS = [
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "customer_name",
    "subtotal",
    "tax",
    "total",
]


def render(case) -> Image.Image:
    _name, num, date, supplier, customer, sub, tax, total = case
    img = Image.new("RGB", (1100, 1400), "white")
    d = ImageDraw.Draw(img)
    title = ImageFont.truetype(BOLD, 52)
    body = ImageFont.truetype(FONT, 36)
    bold = ImageFont.truetype(BOLD, 38)
    d.text((70, 60), "INVOICE", font=title, fill="black")
    lines = [
        f"Invoice Number: {num}",
        f"Invoice Date: {date}",
        f"Supplier: {supplier}",
        f"Customer: {customer}",
        "Currency: BDT",
        "",
        f"Service Item | 1 | {sub:.2f} | {sub:.2f}",
        "",
        f"Subtotal: {sub:.2f}",
        f"Tax: {tax:.2f}",
    ]
    y = 180
    for ln in lines:
        d.text((70, y), ln, font=body, fill="black")
        y += 64
    d.text((70, y + 10), f"Total: {total:.2f}", font=bold, fill="black")
    return img


def degrade(name: str, img: Image.Image) -> Image.Image:
    rng = np.random.default_rng(42)
    if name == "photo_perspective":
        w, h = img.size
        coeffs = find_coeffs(
            [(60, 40), (w - 30, 90), (w - 80, h - 40), (30, h - 90)],
            [(0, 0), (w, 0), (w, h), (0, h)],
        )
        img = img.transform(img.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC)
        return img.filter(ImageFilter.GaussianBlur(0.6))
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    if name == "photo_shadow":
        grad = np.linspace(0.55, 1.0, w, dtype=np.float32)[None, :, None]
        arr = arr * grad
    elif name == "photo_glare":
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt((xx - w * 0.72) ** 2 + (yy - h * 0.25) ** 2)
        glare = np.clip(1.0 - dist / 420.0, 0, 1) ** 2 * 140
        arr = arr + glare[:, :, None]
    elif name == "photo_crumple":
        noise = rng.normal(0, 14, arr.shape[:2])[:, :, None]
        yy, xx = np.mgrid[0:h, 0:w]
        fold = (np.sin(xx / 90.0) * 18 + np.cos(yy / 130.0) * 14)[:, :, None]
        arr = arr + noise + fold
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return img.filter(ImageFilter.GaussianBlur(0.8))
    elif name == "photo_lowlight":
        arr = arr * 0.62 + rng.normal(0, 6, arr.shape[:2])[:, :, None]
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        img = img.rotate(2.5, resample=Image.BICUBIC, fillcolor=(120, 120, 120))
        return ImageEnhance.Contrast(img).enhance(0.9)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def find_coeffs(target, source):
    matrix = []
    for p1, p2 in zip(target, source, strict=True):
        matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    a = np.array(matrix, dtype=float)
    b = np.array(source).reshape(8)
    return np.linalg.solve(a, b).tolist()


def main() -> None:
    results = []
    correct = total_fields = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            name = case[0]
            img = degrade(name, render(case))
            path = os.path.join(tmp, f"{name}.jpg")
            img.save(path, quality=82)
            with open(path, "rb") as fh:
                text, _meta = process_document(f"{name}.jpg", fh.read())
            got = extract_invoice(text)
            truth = dict(zip(FIELDS, case[1:], strict=True))
            per = {}
            for f in FIELDS:
                ok = got.get(f) == truth[f]
                per[f] = {"expected": truth[f], "got": got.get(f), "ok": ok}
                correct += ok
                total_fields += 1
            results.append(
                {
                    "case": name,
                    "fields": per,
                    "correct": sum(v["ok"] for v in per.values()),
                    "of": len(FIELDS),
                }
            )
            print(name, results[-1]["correct"], "/", len(FIELDS))
    report = {
        "dataset": "synthetic realistic-style mobile-photo simulations (invented values)",
        "cases": results,
        "field_accuracy": round(correct / total_fields, 4),
        "correct": correct,
        "total_fields": total_fields,
        "note": "Generated images not committed; rerun this script to reproduce.",
    }
    out = os.path.join(os.path.dirname(__file__), "realistic_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print("field_accuracy", report["field_accuracy"], f"({correct}/{total_fields})")


if __name__ == "__main__":
    main()

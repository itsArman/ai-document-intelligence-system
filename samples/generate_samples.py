"""Regenerate all synthetic sample files (PDF/XLSX/CSV/PNG + degraded scans).

Binary samples are not stored in the GitHub snapshot; run this once after
cloning:  python samples/generate_samples.py
All data is synthetic. Requires the backend requirements (Pillow, PyMuPDF,
openpyxl) which are already pinned in backend/requirements.txt.
"""

import csv
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
LINES = [
    "Invoice Number: INV-2026-001",
    "Invoice Date: 2026-12-15",
    "Supplier: Dhaka Traders Ltd",
    "Customer: Care Home Services",
    "Currency: USD",
    "Subtotal: 200.00",
    "Tax: 20.00",
    "Total: 220.00",
    "Line Items:",
    "Widget A x2 @ 50.00 = 100.00",
    "Widget B x1 @ 100.00 = 100.00",
]
SMOKE = [
    ("Invoice Number", "INV-SMOKE-1"),
    ("Invoice Date", "2026-12-15"),
    ("Supplier", "Smoke Traders"),
    ("Customer", "Test Co"),
    ("Currency", "USD"),
    ("Subtotal", "50.00"),
    ("Tax", "5.00"),
    ("Total", "55.00"),
]


def base_image() -> Image.Image:
    img = Image.new("RGB", (900, 620), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in LINES:
        draw.text((50, y), line, fill="black")
        y += 48
    return img


def degraded(img: Image.Image) -> dict[str, Image.Image]:
    rng = random.Random(42)
    noisy = img.copy()
    px = noisy.load()
    for _ in range(9000):
        x, y = rng.randrange(noisy.width), rng.randrange(noisy.height)
        v = rng.choice([0, 255])
        px[x, y] = (v, v, v)
    return {
        "clean.png": img,
        "skew-7deg.png": img.rotate(7, expand=True, fillcolor="white"),
        "rotated-90.png": img.rotate(-90, expand=True, fillcolor="white"),
        "blurred.png": img.filter(ImageFilter.GaussianBlur(2.2)),
        "noisy.png": noisy,
        "low-contrast.png": ImageEnhance.Contrast(img).enhance(0.35),
        "low-res.png": img.resize((320, 220)).resize((900, 620)),
        "blur-skew-lowcontrast.png": ImageEnhance.Contrast(
            img.rotate(5, expand=True, fillcolor="white").filter(ImageFilter.GaussianBlur(1.6))
        ).enhance(0.45),
    }


BANGLA_LINES = [
    "ইনভয়েস নম্বর: INV-BN-001",
    "তারিখ: ১৫/১২/২০২৬",
    "সরবরাহকারী: ঢাকা ট্রেডার্স লিমিটেড",
    "ক্রেতা: কেয়ার হোম সার্ভিসেস",
    "মুদ্রা: টাকা",
    "উপমোট: ২০০.০০",
    "ভ্যাট: ২০.০০",
    "সর্বমোট: ২২০.০০",
]
_BN_FONTS = [
    "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    "C:/Windows/Fonts/Nirmala.ttf",  # Windows Bengali font
    "C:/Windows/Fonts/vrinda.ttf",
]


def bangla_image() -> Image.Image | None:
    """Synthetic Bangla invoice scan; None if no Bengali font is present."""
    font = None
    for path in _BN_FONTS:
        if Path(path).exists():
            font = ImageFont.truetype(path, 34)
            break
    if font is None:
        return None
    img = Image.new("RGB", (1000, 640), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in BANGLA_LINES:
        draw.text((50, y), line, font=font, fill="black")
        y += 70
    return img


def main() -> None:
    img = base_image()
    img.save(HERE / "sample-invoice-scan.png")
    partial = Image.new("RGB", (700, 260), "white")
    d = ImageDraw.Draw(partial)
    d.text((40, 60), "Invoice Number: INV-IMG-1", fill="black")
    d.text((40, 130), "Total: 99.00", fill="black")
    partial.save(HERE / "sample-scan.png")
    out = HERE / "degraded"
    out.mkdir(exist_ok=True)
    for name, variant in degraded(img).items():
        variant.save(out / name)

    with open(HERE / "sample-invoice.csv", "w", newline="") as f:
        csv.writer(f).writerows(SMOKE)

    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    for row in SMOKE:
        ws.append(list(row))
    wb.save(HERE / "sample-invoice.xlsx")

    import fitz

    doc = fitz.open()
    page = doc.new_page()
    y = 72
    for label, value in SMOKE:
        page.insert_text((72, y), f"{label}: {value}")
        y += 28
    doc.save(HERE / "sample-invoice.pdf")
    bn = bangla_image()
    if bn is not None:
        bn.save(HERE / "sample-invoice-bangla.png")
        bn.rotate(5, expand=True, fillcolor="white").save(HERE / "sample-invoice-bangla-skew.png")
        bn.filter(ImageFilter.GaussianBlur(1.8)).save(HERE / "sample-invoice-bangla-blurred.png")
    print("samples regenerated in", HERE)


if __name__ == "__main__":
    main()

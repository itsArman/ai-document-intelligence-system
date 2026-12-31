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
    # Latin runs (INV-BN-001) need a Latin font: Bengali fonts may lack
    # Latin glyphs and render tofu boxes.
    latin_path = next(
        (
            q
            for q in (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "C:/Windows/Fonts/arial.ttf",
            )
            if Path(q).exists()
        ),
        None,
    )
    latin = ImageFont.truetype(latin_path, 34) if latin_path else font
    img = Image.new("RGB", (1000, 640), "white")
    draw = ImageDraw.Draw(img)
    y = 40
    for line in BANGLA_LINES:
        x = 50
        runs = []
        for ch in line:
            bn = ord(ch) >= 0x900
            if runs and runs[-1][0] == bn:
                runs[-1][1] += ch
            else:
                runs.append([bn, ch])
        for bn, run in runs:
            f = font if bn else latin
            draw.text((x, y), run, font=f, fill="black")
            x += draw.textlength(run, font=f)
        y += 70
    return img


def bangla_recharge_image() -> Image.Image | None:
    """Synthetic Bangla mobile-recharge success screenshot (phone UI style).

    Coloured gradient header, white card, Bangla labels left / values right
    — the screenshot layout that used to come out as garbage extracted text
    because the English OCR pass won over the Bangla one. All data synthetic.
    """
    font_path = next((p for p in _BN_FONTS if Path(p).exists()), None)
    if font_path is None:
        return None
    bold_path = font_path.replace("Regular", "Bold")
    if not Path(bold_path).exists():
        bold_path = font_path
    title = ImageFont.truetype(bold_path, 44)
    label = ImageFont.truetype(font_path, 34)
    value = ImageFont.truetype(bold_path, 36)
    # Bengali fonts often lack Latin glyphs (tofu boxes) — draw Latin/digit
    # runs with a Latin font, Bangla runs with the Bengali font.
    latin_path = next(
        (
            p
            for p in (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
            )
            if Path(p).exists()
        ),
        bold_path,
    )
    latin = ImageFont.truetype(latin_path, 36)

    def _runs(text):
        # Split into Latin vs Bangla runs; drawing char-by-char would break
        # Bangla conjunct shaping (e.g. নভেম্বর).
        runs = []
        for ch in text:
            bn = ord(ch) >= 0x900
            if runs and runs[-1][0] == bn:
                runs[-1][1] += ch
            else:
                runs.append([bn, ch])
        return [(value if bn else latin, run) for bn, run in runs]

    def draw_mixed(draw, x, y, text, fill, anchor_right=False):
        parts = _runs(text)
        if anchor_right:
            x -= sum(draw.textlength(run, font=f) for f, run in parts)
        for f, run in parts:
            draw.text((x, y), run, font=f, fill=fill)
            x += draw.textlength(run, font=f)

    img = Image.new("RGB", (720, 1180), (247, 247, 250))
    draw = ImageDraw.Draw(img)
    for y in range(300):  # pink -> orange gradient header
        t = y / 300
        draw.line(
            [(0, y), (720, y)],
            fill=(int(236 - 30 * t), int(64 + 70 * t), int(122 - 60 * t)),
        )
    draw.ellipse([310, 50, 410, 150], fill=(46, 176, 80))
    draw.line([(335, 100), (355, 122), (388, 78)], fill="white", width=10)
    draw.text((360, 225), "মোবাইল রিচার্জ সফল", font=title, fill="white", anchor="mm")
    draw.rounded_rectangle([40, 340, 680, 1060], radius=24, fill="white")
    draw.ellipse([70, 380, 140, 450], fill=(236, 64, 122))
    draw_mixed(draw, 165, 390, "Mahidul", (30, 30, 30))
    draw_mixed(draw, 165, 438, "01335-169622", (90, 90, 90))
    rows = [
        ("পরিমাণ", "৳160.00"),
        ("খরচ", "৳0"),
        ("ট্রানজেকশন আইডি", "76BQY54T"),
        ("সময়", "16 নভেম্বর 2026, 10:52 AM"),
        ("সর্বমোট", "৳160.00"),
    ]
    y = 520
    for lab, val in rows:
        draw.line([(70, y - 18), (650, y - 18)], fill=(235, 235, 240), width=2)
        draw.text((70, y), lab, font=label, fill=(90, 90, 90))
        draw_mixed(draw, 650, y, val, (30, 30, 30), anchor_right=True)
        y += 105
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
    recharge = bangla_recharge_image()
    if recharge is not None:
        recharge.save(HERE / "sample-bangla-recharge.png")
    print("samples regenerated in", HERE)


if __name__ == "__main__":
    main()

"""Generate 2000 unique synthetic invoice test documents (deterministic seed).

Matches the assessment scenario: digital + scanned PDFs (incl. multi-page),
JPG/PNG/TIFF scans with degraded subsets (skew/rotation/blur/noise/low
contrast/dark/low-res/combined), XLSX (some multi-sheet), XLS, CSV.
Scenario subsets: clean, total math mismatch, missing fields, duplicate
invoice-number pairs, PDF+XLSX cross-verify pairs (matching/differing),
corrupted files. Plus a bonus 1000-page PDF (not counted in the 2000).

All data is synthetic. Usage:
    python evaluation/generate_test_dataset.py [--out PATH] [--seed 42]
Requires Pillow, PyMuPDF, openpyxl (pinned backend deps); xlwt optional
(falls back to XLSX for the XLS slot, noted in the dataset README).
"""

import argparse
import csv
import io
import json
import random
import zipfile
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

FORMAT_COUNTS = [
    ("pdf_digital", 650),
    ("pdf_scan", 150),
    ("jpg", 500),
    ("png", 200),
    ("tiff", 50),
    ("xlsx", 250),
    ("xls", 50),
    ("csv", 150),
]
SCENARIO_COUNTS = [
    ("clean", 1720),
    ("total_mismatch", 100),
    ("missing_fields", 60),
    ("duplicate", 60),  # 30 pairs sharing an invoice number
    ("cross_verify", 40),  # 20 PDF+XLSX pairs
    ("corrupted", 20),
]
SUPPLIER_A = [
    "Dhaka",
    "Chattogram",
    "Khulna",
    "Rajshahi",
    "Sylhet",
    "Barisal",
    "Narayanganj",
    "Gazipur",
    "Cumilla",
    "Rangpur",
    "Mymensingh",
    "Cox",
]
SUPPLIER_B = [
    "Traders",
    "Enterprise",
    "Supplies",
    "Logistics",
    "Pharma",
    "Textiles",
    "Electronics",
    "Foods",
    "Packaging",
    "Medical",
    "Stationery",
    "Engineering",
]
SUPPLIER_C = ["Ltd", "Limited", "Co", "Group", "International", ""]
CUSTOMER_A = [
    "Care",
    "City",
    "Green",
    "United",
    "National",
    "Prime",
    "Royal",
    "Sunrise",
    "Metro",
    "Trust",
    "Hope",
    "Life",
]
CUSTOMER_B = [
    "Hospital",
    "Clinic",
    "Pharmacy",
    "Hotel",
    "School",
    "College",
    "Services",
    "Mart",
    "Diagnostics",
    "Foundation",
    "Institute",
    "Store",
]
ITEMS = [
    "Widget",
    "Gadget",
    "Cable",
    "Adapter",
    "Notebook",
    "Printer Paper",
    "Gloves Box",
    "Syringe Pack",
    "Office Chair",
    "Desk Lamp",
    "Router",
    "Keyboard",
    "Mouse",
    "Monitor Stand",
    "Cleaning Kit",
    "Toner Cartridge",
    "Bandage Roll",
    "Thermometer",
    "File Folder",
    "Pen Set",
]
CURRENCIES = [("USD", "$"), ("BDT", "Tk "), ("EUR", "€"), ("GBP", "£")]
LABEL_SETS = [
    dict(
        num="Invoice Number",
        date="Invoice Date",
        sup="Supplier",
        cus="Customer",
        sub="Subtotal",
        tax="Tax",
        tot="Total",
        cur="Currency",
    ),
    dict(
        num="Bill No",
        date="Bill Date",
        sup="Vendor",
        cus="Billed To",
        sub="Sub Total",
        tax="VAT",
        tot="Grand Total",
        cur="Currency",
    ),
    dict(
        num="Invoice No",
        date="Date",
        sup="Seller",
        cus="Buyer",
        sub="Net Amount",
        tax="Tax Amount",
        tot="Amount Payable",
        cur="Currency",
    ),
]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%m/%d/%Y"]
MISSING_ROTATION = [
    ["total"],
    ["invoice_number"],
    ["supplier_name"],
    ["invoice_date"],
    ["customer_name", "tax"],
    ["subtotal", "tax"],
    ["currency"],
    ["customer_name"],
]


def font(size=21):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_invoice(rng: random.Random, idx: int) -> dict:
    n_items = rng.randint(1, 4)
    items = []
    for _ in range(n_items):
        qty = rng.randint(1, 12)
        price = round(rng.uniform(4, 480), 2)
        items.append(
            dict(
                description=f"{rng.choice(ITEMS)} {chr(65 + rng.randint(0, 25))}",
                quantity=qty,
                unit_price=price,
                amount=round(qty * price, 2),
            )
        )
    subtotal = round(sum(i["amount"] for i in items), 2)
    tax_rate = rng.choice([0, 0.05, 0.075, 0.10, 0.15])
    tax = round(subtotal * tax_rate, 2)
    cur, symbol = rng.choices(CURRENCIES, weights=[45, 35, 10, 10])[0]
    d = date(2025, 1, 1) + timedelta(days=rng.randint(0, 729))
    return dict(
        invoice_number=f"INV-{d.year}-{idx:05d}",
        invoice_date=d.isoformat(),
        supplier_name=(
            f"{rng.choice(SUPPLIER_A)} {rng.choice(SUPPLIER_B)} {rng.choice(SUPPLIER_C)}"
        ).strip(),
        customer_name=f"{rng.choice(CUSTOMER_A)} {rng.choice(CUSTOMER_B)}",
        subtotal=subtotal,
        tax=tax,
        total=round(subtotal + tax, 2),
        currency=cur,
        symbol=symbol,
        line_items=items,
        _date_obj=d,
        _labels=rng.choices(LABEL_SETS, weights=[60, 25, 15])[0],
        _date_fmt=rng.choice(DATE_FORMATS),
        _symbol_total=rng.random() < 0.25,
    )


def visible_fields(inv: dict, missing: list[str]) -> list[tuple[str, str]]:
    """(label, value) rows actually printed on the document."""
    lab = inv["_labels"]
    money = lambda v: f"{v:,.2f}"  # noqa: E731
    total_val = (
        f"{inv['symbol']}{money(inv['total'])}" if inv["_symbol_total"] else money(inv["total"])
    )
    rows = [
        ("invoice_number", lab["num"], inv["invoice_number"]),
        ("invoice_date", lab["date"], inv["_date_obj"].strftime(inv["_date_fmt"])),
        ("supplier_name", lab["sup"], inv["supplier_name"]),
        ("customer_name", lab["cus"], inv["customer_name"]),
        ("currency", lab["cur"], inv["currency"]),
        ("subtotal", lab["sub"], money(inv["subtotal"])),
        ("tax", lab["tax"], money(inv["tax"])),
        ("total", lab["tot"], total_val),
    ]
    return [(label, value) for key, label, value in rows if key not in missing]


def text_lines(inv: dict, missing: list[str]) -> list[str]:
    lines = ["INVOICE", ""]
    lines += [f"{label}: {value}" for label, value in visible_fields(inv, missing)]
    lines += ["", "Line Items:"]
    for it in inv["line_items"]:
        lines.append(
            f"{it['description']} x{it['quantity']} @ {it['unit_price']:,.2f} = {it['amount']:,.2f}"
        )
    return lines


def render_image(inv, missing, rng, degrade=None) -> Image.Image:
    img = Image.new("RGB", (920, 640), "white")
    draw = ImageDraw.Draw(img)
    f, fb = font(21), font(30)
    y = 36
    for i, line in enumerate(text_lines(inv, missing)):
        draw.text((48, y), line, fill="black", font=fb if i == 0 else f)
        y += 46 if i == 0 else 38
    if degrade == "skew":
        img = img.rotate(rng.choice([3, 5, 7, -5]), expand=True, fillcolor="white")
    elif degrade == "rotated90":
        img = img.rotate(-90, expand=True, fillcolor="white")
    elif degrade == "rotated180":
        img = img.rotate(180, expand=True, fillcolor="white")
    elif degrade == "blurred":
        img = img.filter(ImageFilter.GaussianBlur(2.0))
    elif degrade == "noisy":
        px = img.load()
        for _ in range(7000):
            x, y2 = rng.randrange(img.width), rng.randrange(img.height)
            v = rng.choice([0, 255])
            px[x, y2] = (v, v, v)
    elif degrade == "low_contrast":
        img = ImageEnhance.Contrast(img).enhance(0.35)
    elif degrade == "dark":
        img = ImageEnhance.Brightness(img).enhance(0.45)
    elif degrade == "low_res":
        img = img.resize((330, 230)).resize((920, 640))
    elif degrade == "combined":
        img = ImageEnhance.Contrast(
            img.rotate(5, expand=True, fillcolor="white").filter(ImageFilter.GaussianBlur(1.5))
        ).enhance(0.45)
    return img


DEGRADE_CYCLE = [
    None,
    None,
    None,
    "skew",
    "blurred",
    "noisy",
    "low_contrast",
    "rotated90",
    "dark",
    "low_res",
    "combined",
    "rotated180",
]


def pdf_digital(inv, missing, rng, multipage=False) -> bytes:
    import fitz

    doc = fitz.open()
    lines = text_lines(inv, missing)
    page = doc.new_page()
    y = 72
    for line in lines:
        page.insert_text((72, y), line, fontsize=13)
        y += 26
    if multipage:
        for p in range(rng.randint(1, 4)):
            pg = doc.new_page()
            pg.insert_text((72, 72), f"Invoice {inv['invoice_number']} - page {p + 2}", fontsize=13)
            pg.insert_text((72, 110), "Delivery notes and terms (synthetic).", fontsize=11)
            for j, it in enumerate(inv["line_items"]):
                pg.insert_text(
                    (72, 150 + j * 24),
                    f"Item detail: {it['description']} qty {it['quantity']}",
                    fontsize=11,
                )
    return doc.tobytes(deflate=True)


def pdf_scan(inv, missing, rng, degrade) -> bytes:
    import fitz

    img = render_image(inv, missing, rng, degrade)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=72)
    doc = fitz.open()
    page = doc.new_page(width=img.width * 0.75, height=img.height * 0.75)
    page.insert_image(page.rect, stream=buf.getvalue())
    return doc.tobytes(deflate=True)


def xlsx_bytes(inv, missing, rng, multisheet=False) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Invoice"
    for label, value in visible_fields(inv, missing):
        ws.append([label, value])
    ws.append([])
    ws.append(["Line Items"])
    target = wb.create_sheet("Line Items") if multisheet else ws
    if multisheet:
        target.append(["Description", "Quantity", "Unit Price", "Amount"])
    for it in inv["line_items"]:
        if multisheet:
            target.append([it["description"], it["quantity"], it["unit_price"], it["amount"]])
        else:
            target.append(
                [
                    f"{it['description']} x{it['quantity']} @ "
                    f"{it['unit_price']:,.2f} = {it['amount']:,.2f}"
                ]
            )
    if multisheet:
        wb.create_sheet("Notes").append(["Synthetic test invoice - not a real document"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def xls_bytes(inv, missing) -> bytes:
    import xlwt

    wb = xlwt.Workbook()
    ws = wb.add_sheet("Invoice")
    r = 0
    for label, value in visible_fields(inv, missing):
        ws.write(r, 0, label)
        ws.write(r, 1, value)
        r += 1
    r += 1
    ws.write(r, 0, "Line Items")
    for it in inv["line_items"]:
        r += 1
        ws.write(
            r,
            0,
            f"{it['description']} x{it['quantity']} @ "
            f"{it['unit_price']:,.2f} = {it['amount']:,.2f}",
        )
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def csv_bytes(inv, missing) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    for label, value in visible_fields(inv, missing):
        w.writerow([label, value])
    w.writerow([])
    w.writerow(["Line Items"])
    for it in inv["line_items"]:
        w.writerow(
            [
                f"{it['description']} x{it['quantity']} @ "
                f"{it['unit_price']:,.2f} = {it['amount']:,.2f}"
            ]
        )
    return buf.getvalue().encode()


def bonus_1000_page_pdf() -> bytes:
    import fitz

    doc = fitz.open()
    for i in range(1, 1001):
        page = doc.new_page()
        page.insert_text((72, 72), f"Synthetic bulk invoice page {i} of 1000", fontsize=13)
        page.insert_text((72, 110), f"Invoice Number: INV-BULK-{i:05d}", fontsize=12)
        page.insert_text((72, 140), f"Total: {i}.00", fontsize=12)
    return doc.tobytes(deflate=True, garbage=3)


def build_plan(rng):
    """Assign (format, scenario) to 2000 slots; cross-verify pairs forced
    to pdf_digital+xlsx, duplicates paired by shared invoice data."""
    formats = []
    for fmt, n in FORMAT_COUNTS:
        formats += [fmt] * n
    scenarios = []
    for sc, n in SCENARIO_COUNTS:
        scenarios += [sc] * n
    assert len(formats) == len(scenarios) == 2000
    # Reserve cross-verify slots first: 20 pdf_digital + 20 xlsx.
    plan = [None] * 2000
    cross_idx = list(range(40))
    for i in cross_idx:
        plan[i] = ("pdf_digital" if i % 2 == 0 else "xlsx", "cross_verify")
    formats.remove("pdf_digital")
    for _ in range(19):
        formats.remove("pdf_digital")
    for _ in range(20):
        formats.remove("xlsx")
    rest_scenarios = [s for s in scenarios if s != "cross_verify"]
    rng.shuffle(formats)
    rng.shuffle(rest_scenarios)
    j = 0
    for i in range(2000):
        if plan[i] is None:
            plan[i] = (formats[j], rest_scenarios[j])
            j += 1
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(Path.home() / "workspace/your_files/care-guide-2000-test-documents.zip"),
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    try:
        import xlwt  # noqa: F401

        have_xlwt = True
    except ImportError:
        have_xlwt = False

    plan = build_plan(rng)
    # Invoice data per slot; duplicate pairs and cross pairs share data.
    invoices = [make_invoice(rng, i + 1) for i in range(2000)]
    dup_slots = [i for i, (_, s) in enumerate(plan) if s == "duplicate"]
    for a, b in zip(dup_slots[::2], dup_slots[1::2], strict=False):
        invoices[b] = dict(invoices[a])  # same invoice number + fields
    cross_pairs = [(i, i + 1) for i in range(0, 40, 2)]
    for k, (a, b) in enumerate(cross_pairs):
        invoices[b] = dict(invoices[a])
        if k >= 10:  # half the pairs differ in total on the XLSX copy
            invoices[b] = dict(invoices[a])
            invoices[b]["total"] = round(invoices[a]["total"] + 25.00, 2)

    ext = {
        "pdf_digital": "pdf",
        "pdf_scan": "pdf",
        "jpg": "jpg",
        "png": "png",
        "tiff": "tiff",
        "xlsx": "xlsx",
        "xls": "xls" if have_xlwt else "xlsx",
        "csv": "csv",
    }
    counters = Counter()
    degrade_i = Counter()
    rows = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, (fmt, scenario) in enumerate(plan):
            inv = invoices[i]
            counters[fmt] += 1
            n = counters[fmt]
            missing = []
            if scenario == "missing_fields":
                missing = MISSING_ROTATION[i % len(MISSING_ROTATION)]
            if scenario == "total_mismatch":
                inv = dict(inv)
                inv["total"] = round(inv["total"] + rng.choice([5, 10, 25, 50, -7.5]), 2)
            degrade = None
            if fmt in ("jpg", "png", "tiff", "pdf_scan"):
                degrade = DEGRADE_CYCLE[degrade_i[fmt] % len(DEGRADE_CYCLE)]
                degrade_i[fmt] += 1
            if fmt == "pdf_digital":
                data = pdf_digital(inv, missing, rng, multipage=(n % 13 == 0))
            elif fmt == "pdf_scan":
                data = pdf_scan(inv, missing, rng, degrade)
            elif fmt in ("jpg", "png", "tiff"):
                img = render_image(inv, missing, rng, degrade)
                buf = io.BytesIO()
                if fmt == "jpg":
                    img.save(buf, "JPEG", quality=72)
                elif fmt == "png":
                    img.save(buf, "PNG", optimize=True)
                else:
                    img.save(buf, "TIFF", compression="tiff_lzw")
                data = buf.getvalue()
            elif fmt == "xlsx":
                data = xlsx_bytes(inv, missing, rng, multisheet=(n % 3 == 0))
            elif fmt == "xls":
                data = xls_bytes(inv, missing) if have_xlwt else xlsx_bytes(inv, missing, rng)
            else:
                data = csv_bytes(inv, missing)
            if scenario == "corrupted":
                data = data[: max(64, len(data) // 5)]  # truncated file
            tag = scenario + (f"_{degrade}" if degrade else "")
            filename = f"documents/{fmt}/{tag}-{n:04d}.{ext[fmt]}"
            z.writestr(filename, data)

            gt = {
                k: (None if k in missing else inv[k])
                for k in (
                    "invoice_number",
                    "invoice_date",
                    "supplier_name",
                    "customer_name",
                    "subtotal",
                    "tax",
                    "total",
                    "currency",
                )
            }
            rows.append(
                dict(
                    filename=filename,
                    format=fmt,
                    scenario=scenario,
                    degradation=degrade or "",
                    **gt,
                    line_items=inv["line_items"],
                )
            )

        z.writestr("bonus-1000-page.pdf", bonus_1000_page_pdf())

        gt_fields = [
            "filename",
            "format",
            "scenario",
            "degradation",
            "invoice_number",
            "invoice_date",
            "supplier_name",
            "customer_name",
            "subtotal",
            "tax",
            "total",
            "currency",
        ]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=gt_fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in gt_fields})
        z.writestr("ground_truth.csv", buf.getvalue())
        z.writestr("ground_truth.json", json.dumps(rows, indent=1))

        fmt_counts = Counter(r["format"] for r in rows)
        sc_counts = Counter(r["scenario"] for r in rows)
        readme = f"""# 2000 Synthetic Invoice Test Documents

All documents are **synthetic** (generated, seed {args.seed}); no real
invoices, people or companies. Generated by
`evaluation/generate_test_dataset.py` in the project repository.

## Contents
- `documents/<format>/` — exactly 2000 invoice files
- `ground_truth.csv` / `ground_truth.json` — expected fields per file
  (empty/null = missing by design; corrupted files list intended fields
  but are truncated/unreadable)
- `bonus-1000-page.pdf` — extra 1000-page digital PDF (not in the 2000)

## Counts by format
{chr(10).join(f"- {k}: {v}" for k, v in sorted(fmt_counts.items()))}
{"- xls slot written as .xlsx (xlwt unavailable at generation time)" if not have_xlwt else "- xls files are real legacy .xls"}

## Counts by scenario
{chr(10).join(f"- {k}: {v}" for k, v in sorted(sc_counts.items()))}

Image subsets include skewed, rotated 90/180, blurred, noisy,
low-contrast, dark, low-resolution and combined degradations (see the
`degradation` column). Label synonyms (Bill No, Grand Total, VAT, Vendor,
Billed To), varied date formats and USD/BDT/EUR/GBP currencies are mixed in.
~1 in 13 digital PDFs is multi-page; ~1 in 3 XLSX files is multi-sheet.

## How to test
Upload in batches (e.g. 50-100 files at a time) via the dashboard upload
or `POST /documents` (multipart). Processing runs in the background;
poll document status, then compare extracted fields with ground truth.

## Expected behaviour
- clean: fields extracted, no manual-review flag
- total_mismatch: TOTAL_MISMATCH validation error, manual review
- missing_fields: missing fields stay null (never invented), manual review
- duplicate: second copy flagged DUPLICATE_INVOICE
- cross_verify: PDF+XLSX pairs with the same invoice number; half match,
  half differ in total (CROSS_VERIFY_MISMATCH)
- corrupted: processing fails gracefully with an error, no crash
"""
        z.writestr("README.md", readme)

    print(
        f"wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB), "
        f"{len(rows)} documents, xlwt={have_xlwt}"
    )
    print("formats:", dict(Counter(r["format"] for r in rows)))
    print("scenarios:", dict(Counter(r["scenario"] for r in rows)))


if __name__ == "__main__":
    main()

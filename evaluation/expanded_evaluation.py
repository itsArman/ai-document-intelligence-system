"""Expanded labelled evaluation by category (all SYNTHETIC, labelled as such).

Categories: varied layouts, scanned images, line items, register rows,
multi-invoice files, label-less (rules-only here; rules+LLM numbers live
in llm_fallback_report.json). Writes evaluation/expanded_report.json
with per-category field accuracy. No real invoices are claimed.
"""

import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
os.environ["LLM_MODE"] = "off"  # deterministic rules numbers; LLM eval is separate
from app.extraction import extract_invoice
from app.processing import process_document_parts

FIELDS = [
    "invoice_number",
    "invoice_date",
    "supplier_name",
    "customer_name",
    "subtotal",
    "tax",
    "total",
    "currency",
]


def inv_text(n, style="labelled"):
    total = 100 * n
    if style == "labelled":
        return (
            f"Invoice\nInvoice Number: INV-{n}\nDate: 2026-01-0{n}\n"
            f"Supplier: Seller {n} Ltd\nCustomer: Buyer {n}\n"
            f"Widget | 2 | 25.00 | 50.00\nCable | 1 | {total - 60:.2f} | {total - 60:.2f}\n"
            f"Subtotal: {total - 10:.2f}\nTax: 10.00\nTotal: {total:.2f}\nCurrency: USD"
        )
    if style == "synonyms":
        return (
            f"Bill No: INV-{n}\nBill Date: 0{n}/01/2026\nVendor: Seller {n} Ltd\n"
            f"Billed To: Buyer {n}\nNet Amount: {total - 10:.2f}\nVAT Amount: 10.00\n"
            f"Amount Payable: {total:.2f} USD"
        )
    if style == "bangla":
        return (
            f"ইনভয়েস নম্বর: INV-{n}\nতারিখ: 2026-01-0{n}\nসরবরাহকারী: Seller {n} Ltd\n"
            f"ক্রেতা: Buyer {n}\nউপমোট: {total - 10:.2f}\nভ্যাট: 10.00\n"
            f"সর্বমোট: {total:.2f}\nমুদ্রা: USD"
        )
    return (
        f"Seller {n} Ltd supplied goods to Buyer {n}. Reference INV-{n} "
        f"dated 2026-01-0{n}. Goods {total - 10:.2f} USD plus tax 10.00 USD, "
        f"so {total:.2f} USD is payable."
    )


def truth(n):
    return {
        "invoice_number": f"INV-{n}",
        "invoice_date": f"2026-01-0{n}",
        "supplier_name": f"Seller {n} Ltd",
        "customer_name": f"Buyer {n}",
        "subtotal": 100 * n - 10.0,
        "tax": 10.0,
        "total": 100.0 * n,
        "currency": "USD",
    }


def score(result, want):
    ok = 0
    for f in FIELDS:
        got, exp = result.get(f), want[f]
        if isinstance(exp, float):
            ok += got is not None and abs(got - exp) <= 0.005
        else:
            ok += got is not None and str(got).lower() == str(exp).lower()
    return ok


def pdf_bytes(pages):
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if any("\u0980" <= ch <= "\u09ff" for ch in text):
            # Embed a Bengali font so digital Bangla text survives the PDF.
            font = "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"
            if os.path.exists(font):
                page.insert_font(fontname="bengali", fontfile=font)
                page.insert_text((72, 72), text, fontsize=11, fontname="bengali")
                continue
        page.insert_text((72, 72), text, fontsize=11)
    return doc.tobytes()


def image_bytes(text):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (1000, 550), "white")
    ImageDraw.Draw(im).text((30, 30), text, fill="black")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def run_category(name, cases):
    """cases: [(filename, data, [truth,...])] -> per-category accuracy."""
    started = time.monotonic()
    correct = total_fields = records = expected_records = 0
    details = []
    for filename, data, truths in cases:
        parts = process_document_parts(filename, data)
        records += len(parts)
        expected_records += len(truths)
        for part, want in zip(parts, truths, strict=False):
            got = score(extract_invoice(part["text"]), want)
            correct += got
            total_fields += len(FIELDS)
            details.append(
                {
                    "file": filename,
                    "invoice": want["invoice_number"],
                    "fields_correct": f"{got}/{len(FIELDS)}",
                }
            )
    return {
        "category": name,
        "files": len(cases),
        "records_produced": records,
        "records_expected": expected_records,
        "field_accuracy": round(correct / total_fields, 4) if total_fields else None,
        "fields_correct": f"{correct}/{total_fields}",
        "seconds": round(time.monotonic() - started, 2),
        "details": details,
    }


def main():
    categories = []
    bangla_csv = (
        "ইনভয়েস নম্বর,INV-3\nতারিখ,2026-01-03\nসরবরাহকারী,Seller 3 Ltd\n"
        "ক্রেতা,Buyer 3\nউপমোট,290.00\nভ্যাট,10.00\nসর্বমোট,300.00\nমুদ্রা,USD\n"
    ).encode()
    categories.append(
        run_category(
            "varied_layouts",
            [
                ("layout-labelled.pdf", pdf_bytes([inv_text(1)]), [truth(1)]),
                ("layout-synonyms.pdf", pdf_bytes([inv_text(2, "synonyms")]), [truth(2)]),
                ("layout-bangla.csv", bangla_csv, [truth(3)]),
                ("layout-labelled2.pdf", pdf_bytes([inv_text(4)]), [truth(4)]),
            ],
        )
    )
    categories.append(
        run_category(
            "scanned_images",
            [(f"scan-{n}.png", image_bytes(inv_text(n)), [truth(n)]) for n in (1, 2, 3)],
        )
    )
    categories.append(
        run_category(
            "line_items", [(f"items-{n}.pdf", pdf_bytes([inv_text(n)]), [truth(n)]) for n in (1, 2)]
        )
    )
    register = (
        "Invoice Number,Date,Supplier,Customer,Subtotal,Tax,Total,Currency\n"
        + "\n".join(
            f"INV-{n},2026-01-0{n},Seller {n} Ltd,Buyer {n},{100 * n - 10},10,{100 * n},USD"
            for n in (1, 2, 3, 4, 5)
        )
        + "\n"
    ).encode()
    categories.append(
        run_category(
            "register_rows", [("register.csv", register, [truth(n) for n in (1, 2, 3, 4, 5)])]
        )
    )
    categories.append(
        run_category(
            "multi_invoice_files",
            [
                (
                    "multi3.pdf",
                    pdf_bytes([inv_text(1), inv_text(2), inv_text(3)]),
                    [truth(1), truth(2), truth(3)],
                ),
                (
                    "multi2.pdf",
                    pdf_bytes([inv_text(4) + "\n\n" + inv_text(5)]),
                    [truth(4), truth(5)],
                ),
            ],
        )
    )
    categories.append(
        run_category(
            "label_less_rules_only",
            [
                (f"labelless-{n}.pdf", pdf_bytes([inv_text(n, "labelless")]), [truth(n)])
                for n in (1, 2, 3)
            ],
        )
    )
    report = {
        "dataset": "SYNTHETIC labelled cases generated by evaluation/expanded_evaluation.py "
        "(not real invoices; real-world accuracy unmeasured)",
        "llm": "off for this report; rules+LLM label-less numbers in llm_fallback_report.json",
        "categories": categories,
        "overall_field_accuracy": round(
            sum(int(c["fields_correct"].split("/")[0]) for c in categories)
            / sum(int(c["fields_correct"].split("/")[1]) for c in categories),
            4,
        ),
    }
    out = os.path.join(os.path.dirname(__file__), "expanded_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    for c in categories:
        print(
            c["category"],
            c["fields_correct"],
            c["field_accuracy"],
            f"records {c['records_produced']}/{c['records_expected']}",
        )
    print("overall", report["overall_field_accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

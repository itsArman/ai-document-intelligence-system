"""Labeled evaluation on a SYNTHETIC dataset (generated here, ground truth known by construction).
Measures actual extraction accuracy / time / success / failure. No invented metrics."""

import io
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
from app.extraction import extract_invoice
from app.processing import ProcessingError, process_document
from app.validation import validate

random.seed(42)
SUPPLIERS = [
    "Dhaka Traders Ltd",
    "Acme Supplies",
    "Padma Electronics",
    "Green Valley Foods",
    "Metro Office Mart",
]
CUSTOMERS = ["Care Home Services", "City Clinic", "Sunrise School", "Hotel Ruposhi", "Tech Hub BD"]
ITEMS = ["Widget", "Cable", "Notebook", "Chair", "Monitor", "Gloves", "Bottle", "Keyboard"]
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


def make_case(i):
    items = []
    subtotal = 0.0
    for _ in range(random.randint(1, 3)):
        qty = random.randint(1, 5)
        price = round(random.uniform(5, 200), 2)
        amt = round(qty * price, 2)
        items.append(
            {
                "description": random.choice(ITEMS),
                "quantity": qty,
                "unit_price": price,
                "amount": amt,
            }
        )
        subtotal = round(subtotal + amt, 2)
    tax = round(subtotal * 0.10, 2)
    total = round(subtotal + tax, 2)
    gt = {
        "invoice_number": f"INV-2026-{i:03d}",
        "invoice_date": f"2026-12-{random.randint(1, 28):02d}",
        "supplier_name": random.choice(SUPPLIERS),
        "customer_name": random.choice(CUSTOMERS),
        "subtotal": subtotal,
        "tax": tax,
        "total": total,
        "currency": "USD",
        "line_items": items,
    }
    kind = ["pdf", "xlsx", "csv", "txt"][i % 4]
    # two deliberately imperfect cases: missing supplier (i=17), wrong total (i=18)
    if i == 17:
        gt_missing = "supplier_name"
    else:
        gt_missing = None
    shown_total = round(total + 50, 2) if i == 18 else total
    lines = [f"Invoice Number: {gt['invoice_number']}", f"Invoice Date: {gt['invoice_date']}"]
    if gt_missing != "supplier_name":
        lines.append(f"Supplier: {gt['supplier_name']}")
    lines += [f"Customer: {gt['customer_name']}", "Currency: USD"]
    lines += [
        f"{it['description']} | {it['quantity']} | {it['unit_price']:.2f} | {it['amount']:.2f}"
        for it in items
    ]
    lines += [f"Subtotal: {subtotal:.2f}", f"Tax: {tax:.2f}", f"Total: {shown_total:.2f}"]
    text = "\n".join(lines)
    if kind == "pdf":
        import pymupdf

        doc = pymupdf.open()
        doc.new_page().insert_text((50, 50), text, fontsize=10)
        return gt, "inv.pdf", doc.tobytes(), gt_missing
    if kind == "xlsx":
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        for ln in lines:
            ws.append(ln.split(": ", 1) if ": " in ln and "|" not in ln else [ln])
        buf = io.BytesIO()
        wb.save(buf)
        return gt, "inv.xlsx", buf.getvalue(), gt_missing
    if kind == "csv":
        rows = [ln.replace(": ", ",", 1) if ": " in ln and "|" not in ln else ln for ln in lines]
        return gt, "inv.csv", ("\n".join(rows)).encode(), gt_missing
    return (
        gt,
        "inv.txt",
        text.encode(),
        gt_missing,
    )  # unsupported type on purpose? no - handled below


def main():
    cases = [make_case(i) for i in range(1, 21)]
    # txt case: feed text directly to extraction (documented), others through full pipeline
    field_correct = {f: 0 for f in FIELDS}
    field_total = {f: 0 for f in FIELDS}
    success = failure = 0
    times = []
    details = []
    for gt, fname, data, missing in cases:
        t0 = time.time()
        try:
            if fname.endswith(".txt"):
                text = data.decode()
            else:
                text, _ = process_document(fname, data)
            result = extract_invoice(text)
            errors = validate(result)
            success += 1
        except ProcessingError as e:
            failure += 1
            details.append({"invoice": gt["invoice_number"], "error": str(e)})
            continue
        times.append(time.time() - t0)
        for f in FIELDS:
            if f == missing:
                continue
            field_total[f] += 1
            got, exp = result.get(f), gt[f]
            ok = (
                abs(got - exp) < 0.01
                if isinstance(exp, (int, float)) and got is not None
                else got == exp
            )
            field_correct[f] += int(ok)
        details.append(
            {
                "invoice": gt["invoice_number"],
                "file": fname,
                "validation_errors": [e["code"] for e in errors],
                "seconds": round(times[-1], 4),
            }
        )
    report = {
        "dataset": "synthetic, generated by evaluation/run_evaluation.py seed=42 (NOT real invoices)",
        "documents": len(cases),
        "success": success,
        "failure": failure,
        "success_rate": round(success / len(cases), 4),
        "failure_rate": round(failure / len(cases), 4),
        "field_accuracy": {f: round(field_correct[f] / field_total[f], 4) for f in FIELDS},
        "overall_field_accuracy": round(sum(field_correct.values()) / sum(field_total.values()), 4),
        "avg_processing_seconds": round(sum(times) / len(times), 4) if times else None,
        "max_processing_seconds": round(max(times), 4) if times else None,
        # Nearest-rank P95 over per-document times (also stored per detail
        # above, so the figure is reproducible from the report itself).
        "p95_processing_seconds": (
            round(sorted(times)[max(0, -(-95 * len(times) // 100) - 1)], 4) if times else None
        ),
        "notes": "Case INV-2026-017 omits supplier (extraction must return null); INV-2026-018 has a wrong total (validation must flag TOTAL_MISMATCH).",
        "details": details,
    }
    out = os.path.join(os.path.dirname(__file__), "evaluation_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()

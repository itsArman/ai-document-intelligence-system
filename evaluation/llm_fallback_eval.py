"""Free-form invoice evaluation: rules only vs rules + free local LLM.

Synthetic paragraph-style invoices with few/no labels (where regex
extraction returns nulls). Requires a local Ollama server for the "after"
numbers:

    ollama pull qwen2.5:1.5b && ollama serve
    .venv/bin/python evaluation/llm_fallback_eval.py

Writes evaluation/llm_fallback_report.json with real measured results,
including failures. If Ollama is unavailable the report says so honestly
and contains rules-only numbers.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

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

CASES = [
    {
        "name": "paragraph_usd",
        "text": (
            "Dhaka Traders Ltd supplied goods to Care Home Services. The amount "
            "owed comes to 220.00 in USD, including 20.00 tax on a 200.00 "
            "subtotal. Reference INV-FF-1 dated 2026-12-15."
        ),
        "truth": {
            "invoice_number": "INV-FF-1",
            "invoice_date": "2026-12-15",
            "supplier_name": "Dhaka Traders Ltd",
            "customer_name": "Care Home Services",
            "subtotal": 200.00,
            "tax": 20.00,
            "total": 220.00,
            "currency": "USD",
        },
    },
    {
        "name": "paragraph_bdt",
        "text": (
            "On 20 December 2026, Chattogram Packaging shipped cartons for "
            "Rahim Stores. Goods came to 15000 taka before VAT; VAT added "
            "2250 taka, so 17250 taka is payable in total. Bill reference "
            "CP-2026-88. Currency BDT."
        ),
        "truth": {
            "invoice_number": "CP-2026-88",
            "invoice_date": "2026-12-20",
            "supplier_name": "Chattogram Packaging",
            "customer_name": "Rahim Stores",
            "subtotal": 15000.00,
            "tax": 2250.00,
            "total": 17250.00,
            "currency": "BDT",
        },
    },
    {
        "name": "email_style",
        "text": (
            "Dear Green Mart, thank you for your order. We at Sylhet Agro "
            "Supplies have billed you 550.50 EUR in total, which includes "
            "50.50 EUR tax over a 500.00 EUR subtotal. Please quote "
            "SAS-1042 when paying. Issued 05/12/2026."
        ),
        "truth": {
            "invoice_number": "SAS-1042",
            "invoice_date": "2026-12-05",
            "supplier_name": "Sylhet Agro Supplies",
            "customer_name": "Green Mart",
            "subtotal": 500.00,
            "tax": 50.50,
            "total": 550.50,
            "currency": "EUR",
        },
    },
    {
        "name": "minimal_note",
        "text": (
            "Khulna Print House — printing for City Pharmacy, 75.25 GBP all "
            "in (tax 5.25 GBP, goods 70.00 GBP). Note no KP-31, 1 Dec 2026."
        ),
        "truth": {
            "invoice_number": "KP-31",
            "invoice_date": "2026-12-01",
            "supplier_name": "Khulna Print House",
            "customer_name": "City Pharmacy",
            "subtotal": 70.00,
            "tax": 5.25,
            "total": 75.25,
            "currency": "GBP",
        },
    },
    {
        "name": "labelled_control",
        "text": (
            "INVOICE\nInvoice Number: INV-CTL-1\nInvoice Date: 2026-12-10\n"
            "Supplier: Barisal Foods Ltd\nCustomer: Hotel Sea Palace\n"
            "Currency: USD\nSubtotal: 300.00\nTax: 30.00\nTotal: 330.00"
        ),
        "truth": {
            "invoice_number": "INV-CTL-1",
            "invoice_date": "2026-12-10",
            "supplier_name": "Barisal Foods Ltd",
            "customer_name": "Hotel Sea Palace",
            "subtotal": 300.00,
            "tax": 30.00,
            "total": 330.00,
            "currency": "USD",
        },
    },
    {
        "name": "missing_total_honesty",
        "text": (
            "Rajshahi Textiles delivered fabric to Fashion Corner on "
            "2026-11-28. The goods were priced at 900.00 USD before tax; "
            "the final amount will be confirmed later. Reference RT-900."
        ),
        "truth": {
            "invoice_number": "RT-900",
            "invoice_date": "2026-11-28",
            "supplier_name": "Rajshahi Textiles",
            "customer_name": "Fashion Corner",
            "subtotal": 900.00,
            "tax": None,
            "total": None,
            "currency": "USD",
        },
    },
]


def score(result: dict, truth: dict) -> dict:
    per_field = {}
    for f in FIELDS:
        got, want = result.get(f), truth.get(f)
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            per_field[f] = abs(got - want) <= 0.005
        elif want is None:
            per_field[f] = got is None
        else:
            per_field[f] = got is not None and str(got).lower() == str(want).lower()
    return per_field


def run(enabled: bool) -> list[dict]:
    os.environ["LLM_FALLBACK"] = "ollama" if enabled else "disabled"
    from app.extraction import extract_invoice

    rows = []
    for case in CASES:
        started = time.monotonic()
        result = extract_invoice(case["text"])
        latency = round(time.monotonic() - started, 3)
        per_field = score(result, case["truth"])
        rows.append(
            {
                "case": case["name"],
                "fields_correct": f"{sum(per_field.values())}/{len(FIELDS)}",
                "per_field": per_field,
                "extracted": {f: result.get(f) for f in FIELDS},
                "llm": result.get("_llm"),
                "latency_seconds": latency,
            }
        )
        print(case["name"], rows[-1]["fields_correct"], f"{latency}s")
    return rows


def main() -> int:
    print("== rules only ==")
    before = run(enabled=False)
    print("== rules + local LLM ==")
    after = run(enabled=True)
    llm_statuses = {(r["llm"] or {}).get("status") for r in after}

    def accuracy(rows):
        correct = sum(sum(r["per_field"].values()) for r in rows)
        return round(correct / (len(rows) * len(FIELDS)), 4)

    report = {
        "dataset": "synthetic free-form/paragraph invoices (NOT real documents)",
        "model": os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"),
        "llm_statuses": sorted(s for s in llm_statuses if s),
        "rules_only": {
            "field_accuracy": accuracy(before),
            "avg_latency_seconds": round(
                sum(r["latency_seconds"] for r in before) / len(before), 3
            ),
            "cases": before,
        },
        "rules_plus_local_llm": {
            "field_accuracy": accuracy(after),
            "avg_latency_seconds": round(sum(r["latency_seconds"] for r in after) / len(after), 3),
            "cases": after,
        },
        "notes": (
            "LLM values accepted only when grounded in source text; "
            "missing_total_honesty checks the model does not invent a total."
        ),
    }
    out = os.path.join(os.path.dirname(__file__), "llm_fallback_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out)
    print("rules accuracy", report["rules_only"]["field_accuracy"])
    print("rules+LLM accuracy", report["rules_plus_local_llm"]["field_accuracy"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Live Articul8 Bivia check on synthetic scenarios (candidate re-run).

Requires the candidate's own key in the environment — never commit it:

    ARTICUL8_API_KEY=... .venv/bin/python evaluation/articul8_live_check.py

Without a key this prints that the layer is disabled and makes no calls.
Questions are the exact builders from backend/app/ai_decision.py and carry
compact feature summaries only (no raw text/names/amounts). Results are
written to evaluation/articul8_decision_report.json.
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app import ai_decision  # noqa: E402
from app.articul8_client import Articul8Client  # noqa: E402
from app.extraction import extract_invoice  # noqa: E402
from app.validation import needs_review, validate  # noqa: E402

CLEAN = """INVOICE
Invoice Number: INV-SYN-001
Invoice Date: 2026-12-15
Supplier: Dhaka Traders Ltd
Customer: Care Home Services
Currency: USD
Widget A | 2 | 50.00 | 100.00
Widget B | 1 | 100.00 | 100.00
Subtotal: 200.00
Tax: 20.00
Total: 220.00"""


def summary(text, existing=None):
    result = extract_invoice(text)
    errors = validate(result, existing or set())
    return (
        ai_decision.build_feature_summary(result, errors, {"method": "synthetic"}, text),
        needs_review(result, errors),
        result,
    )


def main() -> int:
    client = Articul8Client()
    if not client.active:
        print("Articul8 layer disabled: set ARTICUL8_API_KEY to run the live check.")
        return 0
    scenarios = []
    s, mr, _ = summary(CLEAN)
    scenarios.append(
        (
            "clean_invoice_routing",
            "routing",
            ai_decision.routing_question(s),
            ai_decision.ROUTING_CHOICES,
            "MANUAL_REVIEW" if mr else "AUTO_APPROVE",
        )
    )
    s, mr, _ = summary(CLEAN.replace("Total: 220.00", "Total: 999.00"))
    scenarios.append(
        (
            "total_mismatch_routing",
            "routing",
            ai_decision.routing_question(s),
            ai_decision.ROUTING_CHOICES,
            "MANUAL_REVIEW",
        )
    )
    s, mr, _ = summary("Invoice Number: INV-SYN-002\nTotal: 50.00")
    scenarios.append(
        (
            "missing_fields_routing",
            "routing",
            ai_decision.routing_question(s),
            ai_decision.ROUTING_CHOICES,
            "MANUAL_REVIEW",
        )
    )
    s, mr, _ = summary(CLEAN, existing={"INV-SYN-001"})
    scenarios.append(
        (
            "duplicate_invoice_routing",
            "routing",
            ai_decision.routing_question(s),
            ai_decision.ROUTING_CHOICES,
            "MANUAL_REVIEW",
        )
    )
    receipt = (
        "RECEIPT\nReceipt Number: RCPT-77\nDate: 2026-12-15\n"
        "Supplier: Dhaka Traders Ltd\nCustomer: Care Home Services\n"
        "Currency: USD\nSubtotal: 200.00\nTax: 20.00\nTotal: 220.00\n"
        "Paid in full, thank you."
    )
    s, mr, _ = summary(receipt)
    scenarios.append(
        (
            "receipt_like_document_type",
            "document_type",
            ai_decision.doctype_question(s),
            ai_decision.DOCTYPE_CHOICES,
            None,
        )
    )
    amb = CLEAN + "\nAmount Payable: 220.00\nBalance Due: 120.00"
    result = extract_invoice(amb)
    cands = ai_decision.total_candidates(amb, result)
    scenarios.append(
        (
            "ambiguous_total_candidates",
            "total_candidate",
            ai_decision.candidate_question(cands),
            [c["id"] for c in cands],
            next(c["id"] for c in cands if c["is_extracted_total"]),
        )
    )

    results = []
    for name, kind, question, choices, expected in scenarios:
        r = client.choose(question, choices, kind=kind)
        results.append(
            {
                "scenario": name,
                "kind": kind,
                "choices": choices,
                "rule_expected": expected,
                "value": r.value,
                "probability": r.probability,
                "distribution": r.distribution,
                "status": r.status,
                "abstain": r.abstain,
                "latency_ms": r.latency_ms,
                "agreement_with_rules": (r.value == expected) if expected else None,
            }
        )
        print(name, r.status, r.value, r.probability)
    report = {
        "dataset": "synthetic feature summaries from synthetic invoices (NOT real documents)",
        "verification_route": "live via project client with candidate ARTICUL8_API_KEY env",
        "api": "POST https://api.articul8.ai/bivia/choice (choice decision only)",
        "scenarios": results,
    }
    out = os.path.join(os.path.dirname(__file__), "articul8_decision_report.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=2)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

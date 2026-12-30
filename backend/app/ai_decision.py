"""Advisory AI decision layer (Articul8 Bivia choice API).

Design contract — deterministic rules stay authoritative:
- The rule engine (``validation.py``) decides ``manual_review`` first.
- Bivia is asked for a *second opinion* on three choice questions:
  1. review routing: AUTO_APPROVE / MANUAL_REVIEW / REJECT_DOCUMENT
  2. document type:  INVOICE / RECEIPT / OTHER / UNCERTAIN
  3. total-candidate disambiguation — advisory suggestion ONLY, and only
     when several distinct total-labelled amounts exist. The extracted
     total is never overwritten by the AI pick (applying it would make a
     probabilistic choice silently rewrite financial data; a human
     confirms via the correction endpoint instead).
- AI disagreement with the rules, an abstention, or probability below
  ``ARTICUL8_MIN_PROBABILITY`` (default 0.60) *raises* the manual-review
  flag. The AI can never clear a rule failure or auto-approve over one.
- If the layer is disabled (no key) or the API is unavailable, processing
  continues on rules alone and the status is recorded honestly — an
  advisory outage must not block deterministic processing.

Privacy: questions contain only a compact feature summary (which fields
are present/missing, validation error codes, whether the totals math is
consistent, OCR pass/confidence, duplicate/cross-verify flags, keyword
presence booleans). Raw document text, supplier/customer names, invoice
numbers and amounts are NOT sent.
"""

import logging
import os
import re

from .articul8_client import Articul8Client, ChoiceResult
from .extraction import _num
from .validation import REQUIRED, TOL

log = logging.getLogger("docintel.ai_decision")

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
ROUTING_CHOICES = ["AUTO_APPROVE", "MANUAL_REVIEW", "REJECT_DOCUMENT"]
DOCTYPE_CHOICES = ["INVOICE", "RECEIPT", "OTHER", "UNCERTAIN"]


def min_probability() -> float:
    try:
        return max(0.0, min(1.0, float(os.getenv("ARTICUL8_MIN_PROBABILITY", "0.60"))))
    except ValueError:
        return 0.60


def keyword_flags(text: str) -> dict:
    """Presence booleans only — the text itself never leaves the process."""
    t = (text or "").lower()
    return {
        "mentions_invoice": "invoice" in t,
        "mentions_receipt": "receipt" in t or "cash memo" in t,
        "mentions_tax_invoice": "tax invoice" in t,
        "mentions_credit_note": "credit note" in t,
    }


def build_feature_summary(result: dict, errors: list[dict], meta: dict, text: str) -> dict:
    """Compact, non-identifying summary sent to the choice API."""
    meta = meta or {}
    present = [f for f in FIELDS if result.get(f) is not None]
    missing = [f for f in FIELDS if result.get(f) is None]
    sub, tax, total = result.get("subtotal"), result.get("tax"), result.get("total")
    totals_consistent = abs((sub + tax) - total) <= TOL if None not in (sub, tax, total) else None
    items = result.get("line_items") or []
    items_consistent = (
        abs(round(sum(i.get("amount") or 0 for i in items), 2) - sub) <= TOL
        if items and sub is not None
        else None
    )
    field_meta = result.get("_field_meta") or {}
    required_conf = [
        field_meta.get(f, {}).get("confidence")
        for f in REQUIRED
        if result.get(f) is not None and field_meta.get(f, {}).get("confidence") is not None
    ]
    codes = [e.get("code") for e in errors]
    return {
        "fields_present": present,
        "fields_missing": missing,
        "required_fields_missing": [f for f in REQUIRED if result.get(f) is None],
        "line_items_count": len(items),
        "validation_error_codes": codes,
        "totals_math_consistent": totals_consistent,
        "line_items_math_consistent": items_consistent,
        "duplicate_invoice": "DUPLICATE_INVOICE" in codes,
        "cross_verify_mismatch_fields": sorted(
            {e.get("field") for e in errors if e.get("code") == "CROSS_VERIFY_MISMATCH"}
        ),
        "min_required_field_confidence": min(required_conf) if required_conf else None,
        "processing_method": meta.get("method"),
        "ocr_pass": meta.get("ocr_pass"),
        "ocr_confidence": meta.get("ocr_confidence"),
        "keyword_flags": keyword_flags(text),
    }


def _summary_text(summary: dict) -> str:
    parts = [
        f"fields present: {', '.join(summary['fields_present']) or 'none'}",
        f"fields missing: {', '.join(summary['fields_missing']) or 'none'}",
        f"required fields missing: {', '.join(summary['required_fields_missing']) or 'none'}",
        f"line items: {summary['line_items_count']}",
        f"validation errors: {', '.join(summary['validation_error_codes']) or 'none'}",
        f"subtotal+tax equals total: {summary['totals_math_consistent']}",
        f"line items sum equals subtotal: {summary['line_items_math_consistent']}",
        f"duplicate invoice: {summary['duplicate_invoice']}",
        "cross-verification mismatch fields: "
        + (", ".join(summary["cross_verify_mismatch_fields"]) or "none"),
        f"minimum required-field extraction confidence: {summary['min_required_field_confidence']}",
        f"processing method: {summary['processing_method']}",
        f"OCR pass: {summary['ocr_pass']}, OCR confidence: {summary['ocr_confidence']}",
        "keyword flags: " + ", ".join(f"{k}={v}" for k, v in summary["keyword_flags"].items()),
    ]
    return "; ".join(parts)


def routing_question(summary: dict) -> str:
    return (
        "An invoice-processing system extracted structured fields from a "
        "business document and ran deterministic validation. Based only on "
        "this feature summary, how should the document be routed? "
        "AUTO_APPROVE means the extracted data is complete and internally "
        "consistent enough to accept without a human. MANUAL_REVIEW means a "
        "human should check it (missing fields, math inconsistencies, "
        "duplicates, low confidence). REJECT_DOCUMENT means it does not look "
        "like a usable invoice/receipt at all. Summary: " + _summary_text(summary)
    )


def doctype_question(summary: dict) -> str:
    return (
        "Based only on this feature summary of an extracted business "
        "document, what type of document is it most likely to be? INVOICE "
        "(a bill requesting payment, usually with invoice number, supplier, "
        "customer, tax and total), RECEIPT (proof of payment already made), "
        "OTHER (not a financial document), or UNCERTAIN (not enough "
        "evidence). Summary: " + _summary_text(summary)
    )


_TOTAL_LABEL = re.compile(
    r"(grand\s*total|(?<!sub)total\s*(?:due|amount|payable)?|amount\s*(?:payable|due)|balance\s*due)"
    r"\s*[:#]?\s*(?:৳|Tk\.?|BDT|\$|USD|€|EUR|£|GBP|₹|INR)?\s*"
    r"([-+]?[\d][\d,]*(?:\.\d{2})?)",
    re.IGNORECASE,
)


def total_candidates(text: str, result: dict) -> list[dict]:
    """Distinct total-labelled amounts, described without sending amounts.

    Each candidate is described by label type and math relationships only;
    the amount itself stays local (``amount`` is used for the local
    chosen/suggestion comparison and is stripped before persistence of
    the question, though the candidate amounts are already in the stored
    document result/extracted text locally).
    """
    seen: dict[float, dict] = {}
    for i, m in enumerate(_TOTAL_LABEL.finditer(text or "")):
        amount = _num(m.group(2))
        if amount is None or amount in seen:
            continue
        sub, tax = result.get("subtotal"), result.get("tax")
        seen[amount] = {
            "id": f"CANDIDATE_{chr(65 + len(seen))}",
            "label": re.sub(r"\s+", " ", m.group(1).lower()),
            "position_order": i,
            "amount": amount,
            "equals_subtotal_plus_tax": (
                abs((sub + tax) - amount) <= TOL if None not in (sub, tax) else None
            ),
            "is_extracted_total": result.get("total") == amount,
        }
    return list(seen.values())


def candidate_question(candidates: list[dict]) -> str:
    desc = "; ".join(
        f"{c['id']}: label '{c['label']}', appears at position {c['position_order']} "
        f"among total labels, equals subtotal+tax: {c['equals_subtotal_plus_tax']}"
        for c in candidates
    )
    return (
        "An invoice contains several different total-labelled amounts. "
        "Which candidate is most likely the true final total payable? "
        "Candidates: " + desc
    )


def _assess(result: ChoiceResult, threshold: float) -> dict:
    d = result.to_dict()
    d["low_probability"] = bool(
        result.status == "ok" and (result.probability is None or result.probability < threshold)
    )
    return d


def run_ai_decisions(
    client: Articul8Client,
    result: dict,
    errors: list[dict],
    meta: dict,
    text: str,
    rule_manual_review: bool,
) -> dict:
    """Run advisory Bivia decisions; return the persistable ai_decision dict.

    ``manual_review_raised`` is True only when the AI actively disagrees,
    abstains, is low-probability, or classifies the document as
    OTHER/UNCERTAIN. Disabled/unavailable never raises (rules alone decide)
    and never clears a rule flag.
    """
    threshold = min_probability()
    rule_verdict = "MANUAL_REVIEW" if rule_manual_review else "AUTO_APPROVE"
    base = {
        "provider": "articul8-bivia",
        "advisory": True,
        "rule_verdict": rule_verdict,
        "min_probability": threshold,
        "manual_review_raised": False,
        "reasons": [],
    }
    if not client.active:
        return {
            **base,
            "status": "disabled",
            "routing": None,
            "document_type": None,
            "total_candidate_suggestion": None,
        }

    summary = build_feature_summary(result, errors, meta, text)
    reasons: list[str] = []

    routing = client.choose(routing_question(summary), ROUTING_CHOICES, kind="routing")
    routing_d = _assess(routing, threshold)
    routing_d["agreement"] = routing.value == rule_verdict if routing.status == "ok" else None
    if routing.status == "abstain":
        reasons.append("AI routing abstained")
    elif routing.status == "ok":
        if routing.value != rule_verdict:
            reasons.append(f"AI routing {routing.value} disagrees with rules {rule_verdict}")
        if routing_d["low_probability"]:
            reasons.append("AI routing probability below threshold")

    doctype = client.choose(doctype_question(summary), DOCTYPE_CHOICES, kind="document_type")
    doctype_d = _assess(doctype, threshold)
    if doctype.status == "abstain":
        reasons.append("AI document-type classification abstained")
    elif doctype.status == "ok":
        if doctype.value in ("OTHER", "UNCERTAIN"):
            reasons.append(f"AI document type is {doctype.value}")
        if doctype_d["low_probability"]:
            reasons.append("AI document-type probability below threshold")

    suggestion_d = None
    candidates = total_candidates(text, result)
    if len(candidates) > 1:
        choices = [c["id"] for c in candidates]
        pick = client.choose(candidate_question(candidates), choices, kind="total_candidate")
        suggestion_d = _assess(pick, threshold)
        chosen = next((c["id"] for c in candidates if c["is_extracted_total"]), None)
        suggestion_d.update(
            {
                "advisory_only": True,
                "applied": False,
                "candidates": [{k: v for k, v in c.items() if k != "amount"} for c in candidates],
                "extracted_total_candidate": chosen,
                "suggestion_matches_extracted": (
                    pick.value == chosen if pick.status == "ok" and chosen else None
                ),
            }
        )
        if pick.status == "abstain":
            reasons.append("AI total-candidate disambiguation abstained")
        elif pick.status == "ok":
            if chosen and pick.value != chosen:
                reasons.append("AI suggests a different total candidate (advisory only)")
            if suggestion_d["low_probability"]:
                reasons.append("AI total-candidate probability below threshold")

    statuses = {routing.status, doctype.status}
    status = "ok" if "ok" in statuses else sorted(statuses)[0]
    return {
        **base,
        "status": status,
        "feature_summary": summary,
        "routing": routing_d,
        "document_type": doctype_d,
        "total_candidate_suggestion": suggestion_d,
        "manual_review_raised": bool(reasons),
        "reasons": reasons,
    }

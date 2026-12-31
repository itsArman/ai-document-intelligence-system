"""Validation rules + cross-verification. Uncertain records are flagged, never silently fixed.

Money math is Decimal (ROUND_HALF_UP); bool / NaN / Infinity are rejected
outright (``isinstance(True, int)`` and ``nan < 0`` both used to bypass
validation and break JSON). Negative amounts are allowed only on a
declared credit note (``is_credit_note`` flag). Dates must be ISO
YYYY-MM-DD and currency an ISO 4217 code when present.
"""

import math
import re
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

TOL = 0.02  # float, kept for existing importers (ai_decision)
_TOL_D = Decimal("0.02")
REQUIRED = ["invoice_number", "invoice_date", "supplier_name", "total"]
COMPARE = ["invoice_date", "supplier_name", "customer_name", "subtotal", "tax", "total", "currency"]
MONEY_FIELDS = (
    "subtotal",
    "tax",
    "total",
    "discount",
    "shipping_charge",
    "amount_paid",
    "balance_due",
)
# LLM-filled financial fields always go to a human (BUG-08): a grounded
# number can still be the wrong number on the page.
LLM_FINANCIAL_FIELDS = MONEY_FIELDS

# ISO 4217 alphabetic codes (current + widely used historic/fund codes).
ISO_CURRENCIES = frozenset(
    """
    AED AFN ALL AMD ANG AOA ARS AUD AWG AZN BAM BBD BDT BGN BHD BIF BMD BND BOB BRL BSD BTN BWP
    BYN BZD CAD CDF CHE CHF CHW CLF CLP CNY COP COU CRC CUC CUP CVE CZK DJF DKK DOP DZD EGP ERN
    ETB EUR FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HRK HTG HUF IDR ILS INR IQD IRR ISK
    JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD MAD MDL MGA MKD MMK
    MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD OMR PAB PEN PGK PHP PKR PLN
    PYG QAR RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SLL SOS SRD SSP STN SVC SYP SZL THB
    TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS VED VES VND VUV WST XAF XAG
    XAU XBA XBB XBC XBD XCD XDR XOF XPD XPF XPT XSU XTS XUA XXX YER ZAR ZMW ZWL
    """.split()
)


def _dec(value) -> Decimal | None:
    """Decimal for a real finite number, else None.

    bool, NaN, +/-Infinity, strings and other types are invalid money —
    they must surface as INVALID_NUMERIC, never pass silently.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value)) if math.isfinite(value) else None
    return None


def _is_credit_note(inv: dict) -> bool:
    if inv.get("is_credit_note") or inv.get("credit_note"):
        return True
    doc_type = str(inv.get("document_type") or inv.get("type") or "").lower()
    return "credit" in doc_type and ("note" in doc_type or "memo" in doc_type)


def _valid_iso_date(value) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def validate(inv: dict, existing_numbers: set | None = None) -> list[dict]:
    errors = []

    def err(code, field, msg, severity="error", review=None):
        entry = {"code": code, "field": field, "message": msg, "severity": severity}
        if review is not None:
            entry["review"] = review
        errors.append(entry)

    for f in REQUIRED:
        if inv.get(f) in (None, ""):
            err("MISSING_FIELD", f, f"{f} is missing")

    credit = _is_credit_note(inv)
    money: dict[str, Decimal | None] = {}
    for f in MONEY_FIELDS:
        v = inv.get(f)
        money[f] = _dec(v)
        if v is not None and (money[f] is None or (money[f] < 0 and not credit)):
            err(
                "INVALID_NUMERIC",
                f,
                f"{f} is not a valid {'finite' if credit else 'non-negative finite'} number: {v!r}",
            )

    for f in ("invoice_date", "due_date"):
        v = inv.get(f)
        if v not in (None, "") and not _valid_iso_date(v):
            err("INVALID_DATE", f, f"{f} is not a valid ISO date (YYYY-MM-DD): {v!r}")

    currency = inv.get("currency")
    if currency not in (None, "") and (
        not isinstance(currency, str) or currency.strip().upper() not in ISO_CURRENCIES
    ):
        err("INVALID_CURRENCY", "currency", f"currency is not an ISO 4217 code: {currency!r}")

    sub, tax, total = money["subtotal"], money["tax"], money["total"]
    discount = money["discount"] or Decimal(0)
    shipping = money["shipping_charge"] or Decimal(0)
    if None not in (sub, tax, total):
        expected = sub + tax - discount + shipping
        if abs(expected - total) > _TOL_D:
            err(
                "TOTAL_MISMATCH",
                "total",
                f"subtotal {sub} + tax {tax} - discount {discount} "
                f"+ shipping {shipping} != total {total}",
            )
    elif sub is not None and total is not None and inv.get("tax") is None:
        # Subtotal and total known but tax absent: warn instead of
        # silently assuming zero tax. An unexplained difference also
        # needs a human; an exact match is a visible warning only.
        unexplained = abs((sub - discount + shipping) - total) > _TOL_D
        err(
            "MISSING_TAX",
            "tax",
            f"tax is missing while subtotal {sub} and total {total} are present"
            + (" and they do not reconcile without tax" if unexplained else ""),
            severity="warning",
            review=unexplained,
        )
    paid, balance = money["amount_paid"], money["balance_due"]
    if None not in (total, paid, balance) and abs((total - paid) - balance) > _TOL_D:
        err(
            "BALANCE_MISMATCH",
            "balance_due",
            f"total {total} - paid {paid} != balance due {balance}",
        )

    items = inv.get("line_items") or []
    if items and sub is not None:
        amounts = [_dec(i.get("amount")) for i in items if isinstance(i, dict)]
        if amounts and all(a is not None for a in amounts):
            s = sum(amounts, Decimal(0)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if abs(s - sub) > _TOL_D:
                err("LINE_ITEMS_MISMATCH", "line_items", f"line items sum {s} != subtotal {sub}")
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            err("INVALID_NUMERIC", f"line_items[{i}]", f"line item is not an object: {it!r}")
            continue
        vals = {}
        for key in ("quantity", "unit_price", "amount"):
            raw = it.get(key)
            vals[key] = _dec(raw)
            if raw is not None and (vals[key] is None or (vals[key] < 0 and not credit)):
                err(
                    "INVALID_NUMERIC",
                    f"line_items[{i}].{key}",
                    f"{key} is not a valid finite number: {raw!r}",
                )
        q, p, a = vals["quantity"], vals["unit_price"], vals["amount"]
        if None not in (q, p, a) and abs(q * p - a) > _TOL_D:
            err("LINE_ITEM_MATH", f"line_items[{i}]", f"qty {q} x price {p} != amount {a}")

    if existing_numbers and inv.get("invoice_number") in existing_numbers:
        err(
            "DUPLICATE_INVOICE",
            "invoice_number",
            f"invoice {inv['invoice_number']} already processed",
        )
    return errors


def needs_review(inv, errors):
    # Warnings (e.g. MISSING_TAX with reconciling totals) stay visible in
    # the error list without forcing review, unless flagged review=True.
    if any(e.get("severity") != "warning" or e.get("review") for e in errors or []):
        return True
    # Local-LLM vs rule conflict: rule value was kept, a human decides.
    if (inv.get("_llm") or {}).get("conflict_fields"):
        return True
    meta = inv.get("_field_meta") or {}
    # LLM-filled financial fields are never auto-approved, even when the
    # math reconciles: grounding proves presence, not correctness.
    # Source is checked in _field_meta so a manual correction (which
    # rewrites the source) clears the flag.
    if meta:
        if any(
            meta.get(f, {}).get("source") == "llm_local" and inv.get(f) is not None
            for f in LLM_FINANCIAL_FIELDS
        ):
            return True
    elif set((inv.get("_llm") or {}).get("filled_fields") or []) & set(LLM_FINANCIAL_FIELDS):
        return True
    return any(
        meta.get(f, {}).get("confidence", 1) < 0.7 and inv.get(f) is not None for f in REQUIRED
    )


def cross_verify(a: dict, b: dict) -> list[dict]:
    """PDF-PDF / PDF-Excel cross-verification for the same invoice number."""
    out = []
    if not a.get("invoice_number") or a["invoice_number"] != b.get("invoice_number"):
        return [
            {
                "code": "INVOICE_NUMBER_MISMATCH",
                "field": "invoice_number",
                "message": f"{a.get('invoice_number')!r} != {b.get('invoice_number')!r}",
                "severity": "error",
            }
        ]
    for f in COMPARE:
        va, vb = a.get(f), b.get(f)
        if va is None or vb is None:
            continue
        da, db = _dec(va), _dec(vb)
        if da is not None and db is not None:
            mismatch = abs(da - db) > _TOL_D
        elif isinstance(va, (int, float, Decimal)) or isinstance(vb, (int, float, Decimal)):
            mismatch = True  # bool/NaN/Inf on either side never "matches"
        else:
            mismatch = str(va).strip().lower() != str(vb).strip().lower()
        if mismatch:
            out.append(
                {
                    "code": "CROSS_VERIFY_MISMATCH",
                    "field": f,
                    "message": f"{f}: {va!r} != {vb!r}",
                    "severity": "error",
                }
            )
    return out

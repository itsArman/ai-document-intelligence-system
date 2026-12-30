"""Validation rules + cross-verification. Uncertain records are flagged, never silently fixed."""

TOL = 0.02
REQUIRED = ["invoice_number", "invoice_date", "supplier_name", "total"]
COMPARE = ["invoice_date", "supplier_name", "customer_name", "subtotal", "tax", "total", "currency"]


def validate(inv: dict, existing_numbers: set | None = None) -> list[dict]:
    errors = []

    def err(code, field, msg):
        errors.append({"code": code, "field": field, "message": msg})

    for f in REQUIRED:
        if inv.get(f) in (None, ""):
            err("MISSING_FIELD", f, f"{f} is missing")
    for f in (
        "subtotal",
        "tax",
        "total",
        "discount",
        "shipping_charge",
        "amount_paid",
        "balance_due",
    ):
        v = inv.get(f)
        if v is not None and (not isinstance(v, (int, float)) or v < 0):
            err("INVALID_NUMERIC", f, f"{f} is not a valid non-negative number: {v!r}")
    sub, tax, total = inv.get("subtotal"), inv.get("tax"), inv.get("total")
    discount = inv.get("discount") or 0
    shipping = inv.get("shipping_charge") or 0
    if None not in (sub, tax, total) and abs((sub + tax - discount + shipping) - total) > TOL:
        err(
            "TOTAL_MISMATCH",
            "total",
            f"subtotal {sub} + tax {tax} - discount {discount} "
            f"+ shipping {shipping} != total {total}",
        )
    paid, balance = inv.get("amount_paid"), inv.get("balance_due")
    if None not in (total, paid, balance) and abs((total - paid) - balance) > TOL:
        err(
            "BALANCE_MISMATCH",
            "balance_due",
            f"total {total} - paid {paid} != balance due {balance}",
        )
    items = inv.get("line_items") or []
    if items and sub is not None:
        s = round(sum(i.get("amount") or 0 for i in items), 2)
        if abs(s - sub) > TOL:
            err("LINE_ITEMS_MISMATCH", "line_items", f"line items sum {s} != subtotal {sub}")
    for i, it in enumerate(items):
        q, p, a = it.get("quantity"), it.get("unit_price"), it.get("amount")
        if None not in (q, p, a) and abs(q * p - a) > TOL:
            err("LINE_ITEM_MATH", f"line_items[{i}]", f"qty {q} x price {p} != amount {a}")
    if existing_numbers and inv.get("invoice_number") in existing_numbers:
        err(
            "DUPLICATE_INVOICE",
            "invoice_number",
            f"invoice {inv['invoice_number']} already processed",
        )
    return errors


def needs_review(inv, errors):
    if errors:
        return True
    # Local-LLM vs rule conflict: rule value was kept, a human decides.
    if (inv.get("_llm") or {}).get("conflict_fields"):
        return True
    meta = inv.get("_field_meta", {})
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
            }
        ]
    for f in COMPARE:
        va, vb = a.get(f), b.get(f)
        if va is None or vb is None:
            continue
        mismatch = (
            abs(va - vb) > TOL
            if isinstance(va, (int, float)) and isinstance(vb, (int, float))
            else str(va).strip().lower() != str(vb).strip().lower()
        )
        if mismatch:
            out.append(
                {"code": "CROSS_VERIFY_MISMATCH", "field": f, "message": f"{f}: {va!r} != {vb!r}"}
            )
    return out

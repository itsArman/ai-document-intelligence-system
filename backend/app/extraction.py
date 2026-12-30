"""Rule/regex-first invoice extraction with label synonyms, multiple date
formats, currency symbols and OCR-tolerant money parsing.

Missing values stay None — never invented. Optional free local LLM
fallback (Ollama, guarded/grounded, disabled by default, no paid API or
key — see llm_local.py).
"""

import logging
import re
from datetime import datetime

log = logging.getLogger("docintel.extraction")

# Money token: thousand separators (comma or space), optional decimals, and
# safe OCR digit confusions inside the token (O->0, l/I/|->1). The token must
# start and end with a digit-like character so labels are never swallowed.
_DIGIT = r"[0-9OIl]"
MONEY = (
    rf"[-+]?\d{{1,3}}(?:,\d{{3}})+(?:\.\d{{2}})?"
    rf"|[-+]?\d{{1,3}}(?: \d{{3}})+(?:\.\d{{2}})?"
    rf"|[-+]?{_DIGIT}[\dOIl]*(?:\.\d{{2}})?"
)

# Currency prefix; also OCR misreads of ৳ glued to the amount ("t160.00"
# from RapidOCR, "$160.00"/"৮160.00"/"চ0" from Tesseract ben+eng).
_CUR = r"(?:৳|Tk\.?|BDT|টাকা|\$|USD|€|EUR|£|GBP|₹|INR|[tTচ](?=\d))?"
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def normalise_bangla_digits(text: str) -> str:
    """Bangla digits ০-৯ -> 0-9 so dates/amounts parse with the same rules."""
    return text.translate(_BN_DIGITS)


_LABEL_END = r"\s*[:#]?\s*"
# Stop a name value before the next known label (OCR sometimes merges lines).
_NEXT_LABEL = (
    r"(?=\s+(?:invoice\s*(?:date|number|no\.?)?|customer|supplier|vendor|"
    r"sub\s*total|tax|vat|grand\s+total|total|currency|"
    r"bill(?:ed)?\s+to|seller|buyer|due\s*date|date)\s*[:#]|$)"
)


def _num(s):
    """Parse a money/number string; None if unparseable. Never guesses."""
    if s is None:
        return None
    t = str(s).strip()
    t = re.sub(r"(?i)^(৳|tk\.?|bdt|\$|usd|€|eur|£|gbp|₹|inr)\s*", "", t)
    t = t.replace(",", "").replace(" ", "")
    # OCR digit confusions, only inside an otherwise numeric token
    if re.fullmatch(r"[-+]?[\dOIl.]+", t):
        t = t.translate(str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1"}))
    try:
        return round(float(t), 2)
    except ValueError:
        return None


def _field(value, confidence, source):
    return {
        "value": value,
        "confidence": confidence if value is not None else 0.0,
        "source": source if value is not None else None,
    }


_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_BN_MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "জানুয়ারি",
            "ফেব্রুয়ারি",
            "মার্চ",
            "এপ্রিল",
            "মে",
            "জুন",
            "জুলাই",
            "আগস্ট",
            "সেপ্টেম্বর",
            "অক্টোবর",
            "নভেম্বর",
            "ডিসেম্বর",
        ],
        1,
    )
}
_BN_MONTH_ALT = "|".join(_BN_MONTHS)


def _normalise_date(raw: str) -> str | None:
    """Normalise common date formats to ISO YYYY-MM-DD; None if invalid.

    Slash/dash numeric dates are read day-first (BD convention) unless the
    first part cannot be a day (>31) or the second part cannot be a month.
    """
    t = (
        raw.strip().strip(",").translate(str.maketrans({"O": "0", "o": "0", "s": "5", "S": "5"}))
        if re.search(r"\d", raw) and not re.search(r"[A-Za-z]{3,}", raw)
        else raw.strip().strip(",")
    )
    m = re.fullmatch(rf"(\d{{1,2}})\s+({_BN_MONTH_ALT})\s+(\d{{4}})", t)
    if m:  # Bangla month name: "16 নভেম্বর 2026" -> 2026-11-16
        d, mo, y = int(m.group(1)), _BN_MONTHS[m.group(2)], int(m.group(3))
        try:
            return datetime(y, mo, d).strftime("%Y-%m-%d")
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})", t)
        if m:
            a, b, y = map(int, m.groups())
            d, mo = (a, b) if a <= 31 and b <= 12 else (b, a)
            if y < 100:
                y += 2000
        else:
            m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})", t)
            if m and m.group(2)[:3].lower() in _MONTHS:
                d, mo, y = int(m.group(1)), _MONTHS[m.group(2)[:3].lower()], int(m.group(3))
            else:
                m = re.fullmatch(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", t)
                if m and m.group(1)[:3].lower() in _MONTHS:
                    mo, d, y = _MONTHS[m.group(1)[:3].lower()], int(m.group(2)), int(m.group(3))
                else:
                    return None
    try:
        return datetime(y, mo, d).strftime("%Y-%m-%d")
    except ValueError:
        return None


_DATE = (
    r"([\dO]{4}-[\dOsS]{1,2}-[\dOsS]{1,2}|[\dOsS]{1,2}[/.\-][\dOsS]{1,2}[/.\-][\dOsS]{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]{3,9}\.?,?\s+\d{4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    rf"|\d{{1,2}}\s+(?:{_BN_MONTH_ALT})\s+\d{{4}})"
)

# [il1]nvoice / \s* between label words: OCR misreads "I" and drops spaces
# ("InvoiceNumber:") on blurred scans — both observed in robustness tests.
PATTERNS = {
    "invoice_number": [
        rf"[il1]nvoice\s*(?:no\.?|number|#){_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
        rf"\bbill\s*(?:no\.?|number|#){_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
        rf"\breceipt\s*(?:no\.?|number|#){_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
        r"\binv\s*[:#]\s*([A-Za-z0-9][A-Za-z0-9\-/]*)",
        rf"(?:ইনভয়েস|চালান|বিল)\s*(?:নম্বর|নং|নাম্বার)?{_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
        rf"(?:ট্রানজেকশন|লেনদেন)\s*(?:আইডি|নম্বর|নং)?{_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
        rf"\btransaction\s*(?:id|no\.?|number){_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
    ],
    "invoice_date": [
        rf"[il1]nvoice\s*date{_LABEL_END}{_DATE}",
        rf"\b(?:bill\s*)?date{_LABEL_END}{_DATE}",
        rf"\bdated{_LABEL_END}{_DATE}",
        rf"(?:ইনভয়েস\s*)?(?:তারিখ|সময়){_LABEL_END}{_DATE}",
        rf"(\d{{1,2}}\s+(?:{_BN_MONTH_ALT})\s+\d{{4}})",
    ],
    "supplier_name": [
        rf"\bsupplier(?:\s*name)?{_LABEL_END}(.+?){_NEXT_LABEL}",
        rf"\bvendor(?:\s*name)?\s*[:#]\s*(.+?){_NEXT_LABEL}",  # colon required: "Vendor" can be part of a name
        rf"\bsold\s*by{_LABEL_END}(.+?){_NEXT_LABEL}",
        rf"\bfrom\s*[:#]\s*(.+?){_NEXT_LABEL}",
        rf"\bseller(?:\s*name)?\s*[:#]\s*(.+?){_NEXT_LABEL}",  # "Seller 3 Ltd" is a name, not a label
        rf"(?:সরবরাহকারী|বিক্রেতা)(?:\s*নাম)?{_LABEL_END}(.+?)(?:\n|$)",
    ],
    "customer_name": [
        rf"\bcustomer(?:\s*name)?{_LABEL_END}(.+?){_NEXT_LABEL}",
        rf"\bbill(?:ed)?\s*to{_LABEL_END}(.+?){_NEXT_LABEL}",
        rf"\bbuyer(?:\s*name)?\s*[:#]\s*(.+?){_NEXT_LABEL}",
        rf"\bclient(?:\s*name)?{_LABEL_END}(.+?){_NEXT_LABEL}",
        rf"(?:ক্রেতা|গ্রাহক|প্রাপক)(?:\s*নাম)?{_LABEL_END}(.+?)(?:\n|$)",
    ],
    "subtotal": [
        rf"\bsub\s*total{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\bnet\s*amount{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?:উপমোট|সাবটোটাল){_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?<!মোট )(?<!সর্ব)পরিমাণ{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "tax": [
        rf"\btax(?:\s*\(\d+(?:\.\d+)?%\))?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\bvat(?:\s*\(\d+(?:\.\d+)?%\))?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\bgst(?:\s*\(\d+(?:\.\d+)?%\))?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\b(?:tax|vat)\s*amount{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?:ভ্যাট|কর)(?:\s*\(\d+(?:\.\d+)?%\))?{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "total": [
        rf"\bgrand\s*total{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\btotal\s*(?:due|amount|payable)?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"\bamount\s*(?:payable|due){_LABEL_END}{_CUR}\s*({MONEY})",
        rf"সর্বমোট{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?<!উপ)(?<!সর্ব)মোট\s*(?:টাকা|পরিমাণ)?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"পরিশোধযোগ্য(?:\s*টাকা)?{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "due_date": [
        rf"\bdue\s*date{_LABEL_END}{_DATE}",
        rf"\bpayment\s*due{_LABEL_END}{_DATE}",
        rf"পরিশোধের\s*তারিখ{_LABEL_END}{_DATE}",
    ],
    "po_number": [
        rf"\b(?:p\.?o\.?|purchase\s*order)\s*(?:no\.?|number|#)?{_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-/]*)",
    ],
    "payment_terms": [
        rf"\bpayment\s*terms{_LABEL_END}(.+?)(?:\n|$)",
        rf"\bterms{_LABEL_END}(net\s*\d+|cod|cash[^\n]*)",
    ],
    "discount": [
        rf"\bdiscount{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"ছাড়{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "shipping_charge": [
        rf"\b(?:shipping|delivery)(?:\s*charge)?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?:ডেলিভারি|পরিবহন)\s*(?:চার্জ|খরচ)?{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"(?:খরচ|চার্জ|সার্ভিস\s*চার্জ){_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "amount_paid": [
        rf"\b(?:amount\s*)?paid{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"পরিশোধিত{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "balance_due": [
        rf"\bbalance\s*due{_LABEL_END}{_CUR}\s*({MONEY})",
        rf"বকেয়া{_LABEL_END}{_CUR}\s*({MONEY})",
    ],
    "supplier_address": [
        rf"\bsupplier\s*address{_LABEL_END}(.+?)(?:\n|$)",
        rf"সরবরাহকারীর\s*ঠিকানা{_LABEL_END}(.+?)(?:\n|$)",
    ],
    "customer_address": [
        rf"\b(?:customer|billing|delivery)\s*address{_LABEL_END}(.+?)(?:\n|$)",
        rf"(?:ক্রেতার|গ্রাহকের)\s*ঠিকানা{_LABEL_END}(.+?)(?:\n|$)",
    ],
    "supplier_phone": [
        rf"\b(?:phone|mobile|tel(?:ephone)?){_LABEL_END}([+\d][\d\s\-]{{6,}}\d)",
        rf"(?:ফোন|মোবাইল(?!\s*নম্বর)){_LABEL_END}([+\d][\d\s\-]{{6,}}\d)",
    ],
    "supplier_email": [
        rf"\b(?:e-?mail){_LABEL_END}([\w.+-]+@[\w-]+\.[\w.]+)",
        r"([\w.+-]+@[\w-]+\.[\w.]+)",
    ],
    "tax_id": [
        rf"\b(?:vat\s*(?:reg(?:istration)?|id)|tin|bin|tax\s*id)\s*(?:no\.?|number)?{_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-]*)",
        rf"(?:ভ্যাট\s*(?:রেজিস্ট্রেশন|নম্বর)|টিন|বিন){_LABEL_END}([A-Za-z0-9][A-Za-z0-9\-]*)",
    ],
    "currency": [
        r"\bcurrency\s*[:#]?\s*([A-Za-z]{3})\b",
        r"\b(USD|EUR|GBP|BDT|INR)\b",
    ],
}
NUMERIC = {"subtotal", "tax", "total", "discount", "shipping_charge", "amount_paid", "balance_due"}
_SYMBOL_CURRENCY = {"৳": "BDT", "$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}


def _clean_name(raw: str) -> str:
    # Blur/low-res OCR drops spaces: "CareHomeServices" -> "Care Home Services"
    raw = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw)
    return re.sub(r"\s+", " ", raw).strip(" ,|:-")


_ITEM_LABELS = (
    "description",
    "item",
    "items",
    "line items",
    "subtotal",
    "sub total",
    "total",
    "grand total",
    "tax",
    "vat",
    "invoice",
    "supplier",
    "customer",
    "currency",
    "amount payable",
    "balance due",
    "page",
    "date",
    "quantity",
    "qty",
    "unit price",
    "price",
    "amount",
    "বিবরণ",
    "পণ্যের নাম",
    "পণ্য",
    "পরিমাণ",
    "দর",
    "মোট",
    "সর্বমোট",
    "উপমোট",
)

# A numeric table cell: optional currency, thousand separators, optional
# decimals (prices are often whole taka: "750", not only "750.00"), OCR
# digit confusions tolerated inside the token.
_CELL = rf"(?:{_CUR}\s*)?[-+]?{_DIGIT}[\dOIl,]*(?:\.\d{{1,2}})?"
_QTY = rf"[-+]?{_DIGIT}[\dOIl,]*(?:\.\d{{1,3}})?"
# Item names: Latin or Bangla, may contain digits/units/punctuation
# ("Cotton Shirt (Blue)", "Rice & Oil 5kg", "চাল ৫ কেজি" after digit
# normalisation). Must start with a letter so dates/ids never qualify.
_NAME = r"[A-Za-z\u0980-\u09FF][A-Za-z0-9\u0980-\u09FF .\-&()/+'%]*?"
_SERIAL = r"(?:#?\d{1,3}\s*[.)]\s*|[-*•]\s*)?"

# Lines that end an item block: totals/tax/discount/shipping/payment
# summary rows, English or Bangla, label form only ("Total: 220.00",
# "সর্বমোট ৳160.00") so an item like "Total Care Shampoo 2 100 200"
# is not mistaken for the summary.
_STOP_LINE = re.compile(
    r"^(?:sub\s*total|grand\s*total|total|tax|vat|gst|discount|shipping|"
    r"delivery(?:\s*charge)?|balance\s*due|amount\s*(?:paid|payable|due)|"
    r"paid|payment\s*terms|terms|thank|notes?|উপমোট|সর্বমোট|মোট(?:\s*টাকা)?|"
    r"ভ্যাট|কর|ছাড়|ডেলিভারি|পরিবহন|বকেয়া|পরিশোধিত|পরিশোধযোগ্য)"
    rf"\s*[:#]?\s*(?:{_CELL})?\s*$",
    re.IGNORECASE,
)
_HEADER_WORDS = {
    "quantity": ("quantity", "qty", "পরিমাণ", "সংখ্যা"),
    "unit_price": ("unit price", "price", "rate", "দর", "একক মূল্য", "মূল্য"),
    "amount": ("amount", "total", "মোট", "টাকা"),
}
_NAME_WORDS = ("description", "item", "product", "particulars", "বিবরণ", "পণ্যের নাম", "পণ্য", "নাম")


def _header_columns(line: str) -> list[str] | None:
    """Column order if ``line`` is an item-table header, else None.

    Recognises "Description Quantity Unit Price Amount",
    "Item | Qty | Rate | Amount", "পণ্যের নাম পরিমাণ দর মোট", and a bare
    "Line Items:" / "পণ্যের তালিকা" block opener (default column order).
    """
    low = re.sub(r"[|:\-]", " ", line.lower())
    low = re.sub(r"\s+", " ", low).strip()
    if low in ("line items", "items", "item details", "পণ্যের তালিকা", "পণ্য তালিকা"):
        return ["quantity", "unit_price", "amount"]
    if not any(w in low for w in _NAME_WORDS):
        return None
    found = []
    for col, words in _HEADER_WORDS.items():
        positions = [low.find(w) for w in words if w in low]
        if positions:
            found.append((min(positions), col))
    if len(found) < 2:  # a header needs at least two numeric columns
        return None
    return [col for _, col in sorted(found)]


def extract_line_items(text: str) -> list[dict]:
    """Parse line items with their names, in every common invoice layout:

    - ``Widget A | 2 | 50.00 | 100.00`` (pipe / OCR-mangled separators,
      also several items merged into one OCR line)
    - ``Widget A x2 @ 50.00 = 100.00`` and ``Widget A 2 x 50.00 = 100.00``
    - plain table rows ``Widget A    2    500.00    1000.00`` with or
      without a serial number, currency symbols, thousand separators,
      whole-number prices, Bangla names/digits
    - rows under a detected table header (English/Bangla), where the
      header fixes which numeric column is qty / price / amount, and
      name+amount or name+qty+amount rows are accepted
    - name-only rows with a single amount inside an item block

    The block stops at subtotal/total/tax/discount/shipping summary
    lines. Missing qty/price stay None — never invented.
    """
    text = normalise_bangla_digits(text)
    items = []
    seen = set()

    def add(desc, qty, price, amt):
        desc = re.sub(r"\s+", " ", str(desc)).strip(" ,|:-")
        desc = re.sub(r"(?i)^(usd|eur|gbp|bdt|inr|currency)\s+", "", desc)
        desc = re.sub(r"^\d{1,3}\s*[.)]\s*", "", desc)
        low = desc.lower()
        if (
            not desc
            or len(desc) < 2
            or amt is None
            or amt < 0
            or (qty is not None and not 0 < qty <= 100000)
            or (price is not None and price < 0)
            or low in _ITEM_LABELS
            or any(low.startswith(lbl + ":") for lbl in _ITEM_LABELS)
            or ":" in desc
            or not re.search(r"[A-Za-z\u0980-\u09FF]", desc)
        ):
            return False
        key = (low, qty, price, amt)
        if key in seen:
            return False
        seen.add(key)
        items.append({"description": desc, "quantity": qty, "unit_price": price, "amount": amt})
        return True

    def add_nums(desc, nums, columns=None):
        """Map trailing numeric cells to qty/price/amount by count/header."""
        if len(nums) >= 3:
            return add(desc, nums[-3], nums[-2], nums[-1])
        if len(nums) == 2:
            if columns and len(columns) == 2:
                vals = dict(zip(columns, nums, strict=True))
                return add(desc, vals.get("quantity"), vals.get("unit_price"), vals.get("amount"))
            # Default reading: qty + amount (unit price not printed).
            return add(desc, nums[0], None, nums[1])
        if len(nums) == 1:
            return add(desc, None, None, nums[0])
        return False

    sep = r"[|↓\[\]Il!/丨]"
    columns = None  # numeric column order from the last header row seen
    in_block = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # OCR reads "|" as a standalone "1" ("Widget A 1 2 1 50.00 1
        # 100.00") — but a lone qty of 1 in a plain table row
        # ("Widget B 1 100 100") is a quantity, not a separator. Only
        # convert when the line already has pipes or several such "1"s.
        if "|" in line or "↓" in line or len(re.findall(r"(?<=\s)1(?=\s\d)", line)) >= 2:
            line = re.sub(r"(?<=\d)\s1\s(?=\d)", " | ", line)
            line = re.sub(r"(?<=[A-Za-z])\s1\s(?=\d)", " | ", line)
        header = _header_columns(line)
        if header is not None:
            columns, in_block = header, True
            continue
        if _STOP_LINE.match(line):
            in_block, columns = False, None
            continue
        # Several items merged into one OCR line (rotated scans), pipe or
        # "name x qty @ price = amount" form, kept in document order.
        merged = list(
            re.finditer(
                rf"({_NAME})\s*[|↓]\s*({_QTY})\s*[|↓]\s*({_CELL})\s*[|↓]\s*({_CELL})",
                line,
            )
        )
        if merged:
            for m in merged:
                add(m.group(1), _num(m.group(2)), _num(m.group(3)), _num(m.group(4)))
            continue
        merged = list(
            re.finditer(
                rf"{_SERIAL}({_NAME})\s*[x×]\s*({_QTY})(?![\d.])\s*@\s*"
                rf"({_CELL})\s*(?:=|-|—)?\s*({_CELL})\s*[|↓]?\s*$",
                line,
                re.IGNORECASE,
            )
        )
        if merged:
            for m in merged:
                add(m.group(1), _num(m.group(2)), _num(m.group(3)), _num(m.group(4)))
            continue
        # Pipe / spreadsheet row: name, then numeric cells ("-" = absent,
        # emitted by the spreadsheet pipeline to keep column positions).
        # Only pipe-parse lines that actually contain a pipe-like mark;
        # otherwise "তারিখ: 15/12/2026" would split on "/" into a fake item.
        parts = [p.strip() for p in re.split(sep, line)] if re.search(r"[|↓\[\]丨]", line) else []
        parts = [p for p in parts if p != ""]
        if len(parts) >= 2 and re.search(r"[A-Za-z\u0980-\u09FF]", parts[0]):
            cells = parts[1:]
            if all(c == "-" or _num(c) is not None for c in cells):
                nums = [_num(c) for c in cells]
                if len(nums) >= 3:
                    if add(parts[0], nums[-3], nums[-2], nums[-1]):
                        continue
                elif len(nums) == 2 and columns and len(columns) == 2:
                    if add_nums(parts[0], nums, columns):
                        continue
                elif len(nums) == 2 and nums[0] is not None and nums[1] is not None:
                    if add(parts[0], nums[0], None, nums[1]):
                        continue
                elif len(nums) == 1 and nums[0] is not None and in_block:
                    if add(parts[0], None, None, nums[0]):
                        continue
        # qty x price = amount
        m = re.match(
            rf"{_SERIAL}({_NAME})\s+({_QTY})\s*[x×]\s*({_CELL})\s*=\s*({_CELL})\s*[|↓]?\s*$",
            line,
            re.IGNORECASE,
        )
        if m and add(m.group(1), _num(m.group(2)), _num(m.group(3)), _num(m.group(4))):
            continue
        # Plain table row: name + trailing numeric columns separated by
        # spaces/tabs/OCR separator runs. Three columns anywhere; two or
        # one column only inside a header block (or with a decimal /
        # currency amount) so ordinary label lines are not swallowed.
        m = re.match(
            rf"{_SERIAL}({_NAME})[\s|↓\[\]/Il!丨]+({_CELL})"
            rf"(?:[\s|↓\[\]/Il!丨]+({_CELL}))?"
            rf"(?:[\s|↓\[\]/Il!丨]+({_CELL}))?\s*$",
            line,
        )
        if m:
            nums = [_num(g) for g in m.groups()[1:] if g is not None]
            if all(n is not None for n in nums):
                if len(nums) == 3:
                    add(m.group(1), nums[0], nums[1], nums[2])
                    continue
                if len(nums) == 2 and (in_block or "." in line or re.search(r"[৳$€£₹]", line)):
                    if add_nums(m.group(1), nums, columns if in_block else None):
                        continue
                if len(nums) == 1 and (in_block or re.search(r"[৳$€£₹]", line)):
                    if add(m.group(1), None, None, nums[0]):
                        continue
        # A non-item section label ("Notes: ...") ends the block.
        if in_block and re.match(r"^[A-Za-z\u0980-\u09FF][^:]{1,40}:\s*\S", line):
            in_block, columns = False, None
    return items


_KNOWN_LABEL_WORDS = (
    "invoice",
    "bill",
    "receipt",
    "date",
    "supplier",
    "vendor",
    "seller",
    "customer",
    "buyer",
    "client",
    "subtotal",
    "sub total",
    "net amount",
    "tax",
    "vat",
    "gst",
    "total",
    "grand total",
    "amount payable",
    "balance due",
    "currency",
    "due date",
    "payment",
    "discount",
    "shipping",
    "delivery",
    "paid",
    "address",
    "phone",
    "mobile",
    "email",
    "tin",
    "bin",
    "terms",
    "description",
    "item",
    "quantity",
    "price",
    "ইনভয়েস",
    "চালান",
    "তারিখ",
    "সরবরাহকারী",
    "বিক্রেতা",
    "ক্রেতা",
    "গ্রাহক",
    "উপমোট",
    "ভ্যাট",
    "কর",
    "মোট",
    "সর্বমোট",
    "মুদ্রা",
    "ছাড়",
    "বকেয়া",
    "ঠিকানা",
    "ফোন",
    "মোবাইল",
    "পরিমাণ",
    "খরচ",
    "চার্জ",
    "সময়",
    "ট্রানজেকশন",
    "লেনদেন",
    "প্রাপক",
    "সার্ভিস চার্জ",
)


_BD_PHONE = r"(?:\+?880|0)1[3-9]\d{2}[- ]?\d{6}"


def extract_extra_fields(text: str, limit: int = 40) -> dict:
    """Dynamic fields: every other label/value pair in the document.

    A document keeps however many fields it actually has — known
    invoice/receipt labels are normalised into structured fields, unknown
    labels (Bangla preserved, e.g. ব্যাংক, মোবাইল নম্বর) become their own
    fields. Handles ``label: value`` and screenshot-style ``label value``
    (value starting with a digit/currency/id). Bounded, never invented:
    only literal pairs from the document text.
    """
    out = {}

    def add(label, value):
        label = re.sub(r"\s+", " ", label).strip(" :#|-")
        value = value.strip(" :#|")
        low = label.lower()
        if not label or not value or label in out or len(out) >= limit:
            return
        if low != "মোবাইল নম্বর" and any(
            low == k or low.startswith(k + " ") for k in _KNOWN_LABEL_WORDS
        ):
            return
        out[label] = value

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(
            r"^([A-Za-z\u0980-\u09FF][A-Za-z0-9 /&()\-\u0980-\u09FF]{1,40}?)\s*[:#]\s*(\S.{0,120})$",
            line,
        )
        if m:
            add(m.group(1), m.group(2))
            continue
        # Screenshot rows without a colon: "মোবাইল নম্বর 01335-169622",
        # "Branch Code 1234" — label words, then a value that starts with
        # a digit / currency / + / id-like token.
        m = re.match(
            r"^([A-Za-z\u0980-\u09FF][A-Za-z\u0980-\u09FF /&()\-]{1,40}?)\s{1,}"
            r"([+\d৳$€£₹][\w\-+.,/ ]{0,60})$",
            line,
        )
        if m and len(m.group(1).split()) <= 4:
            add(m.group(1), m.group(2))
            continue
        # A bare BD mobile number line (recipient block in screenshots).
        if re.fullmatch(_BD_PHONE, line):
            add("মোবাইল নম্বর", line)
    return out


def llm_fallback(text: str, missing_fields: list[str]) -> dict:
    """Free local LLM structured extraction (Ollama), guarded.

    Auto-detected when Ollama + model are present (``LLM_MODE=auto``);
    no paid API, no key.
    Returns only *grounded* values (literally present in the source text);
    ungrounded model output is rejected. Any failure returns {} so missing
    fields remain null (never invented).
    """
    from . import llm_local

    outcome = llm_local.query_llm(text, missing_fields)
    grounded = {}
    for f, v in outcome["values"].items():
        accepted = llm_local.ground_value(f, v, text)
        if accepted is not None:
            grounded[f] = accepted
    return grounded


def extract_invoice(text: str) -> dict:
    """Extract structured invoice fields from text.

    Returns flat field values plus ``line_items`` and ``_field_meta``
    (per-field value/confidence/source). Missing fields are None.
    """
    # ৳ misread as Bangla ৮ glued to Latin digits ("৮160.00") — restore the
    # currency sign before digit normalisation would turn it into 8160.
    text = re.sub(r"(?<![0-9০-৯])৮(?=[0-9])", "৳", text)
    text = normalise_bangla_digits(text)
    fields = {}
    for name, pats in PATTERNS.items():
        value, conf = None, 0.0
        for i, p in enumerate(pats):
            m = re.search(p, text, re.IGNORECASE | re.MULTILINE)
            if not m:
                continue
            raw = m.group(1).strip().strip(",")
            if name in NUMERIC:
                value = _num(raw)
            elif name in ("invoice_date", "due_date"):
                value = _normalise_date(raw)
            elif name == "currency":
                value = raw.upper() if raw.upper() in ("USD", "EUR", "GBP", "BDT", "INR") else None
            elif name in (
                "supplier_name",
                "customer_name",
                "supplier_address",
                "customer_address",
                "payment_terms",
            ):
                value = _clean_name(raw) or None
            elif name == "invoice_number":
                # OCR reads the I in INV as 1/l: "1NV-2026-001" -> "INV-2026-001"
                value = re.sub(r"^[1l](?=NV[-/])", "I", raw, flags=re.IGNORECASE)
            else:
                value = raw
            if value is not None:
                conf = 0.95 if i == 0 or (name == "total" and i == 1) else 0.85
                break
        fields[name] = _field(value, conf, "regex")
    # Recipient block in screenshots: a name line directly above a BD
    # mobile number line ("Mahidul\n01335-169622") is the customer.
    if fields["customer_name"]["value"] is None:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for i in range(len(lines) - 1):
            if re.fullmatch(_BD_PHONE, lines[i + 1]) and re.fullmatch(
                r"[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}|[\u0980-\u09FF ]{2,40}", lines[i]
            ):
                fields["customer_name"] = _field(lines[i], 0.75, "recipient_block")
                break
    # Currency from symbol if no explicit code was found (e.g. "Total: ৳1,200").
    # Bangla money labels + a $- or t-prefixed amount means ৳ was misread.
    if (
        fields["currency"]["value"] is None
        and re.search(r"(সর্বমোট|পরিমাণ|মোট|খরচ)", text)
        and re.search(r"[$tT]\s?\d", text)
    ):
        fields["currency"] = _field("BDT", 0.75, "currency_symbol_misread")
    if fields["currency"]["value"] is None:
        for symbol, code in _SYMBOL_CURRENCY.items():
            if symbol in text:
                fields["currency"] = _field(code, 0.80, "currency_symbol")
                break
        else:
            if re.search(r"\bTk\.?\s*[\d,]", text) or "টাকা" in text:
                fields["currency"] = _field("BDT", 0.80, "currency_symbol")
    items = extract_line_items(text)
    # Structured LLM stage (auto-detected local Ollama): only for
    # missing / low-confidence fields, so clean labelled invoices stay fast;
    # grounded values only, never overwrites a rule-extracted value.
    from . import llm_local

    ask = [
        k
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
        if fields[k]["value"] is None or fields[k]["confidence"] < 0.9
    ]
    llm_info = {
        "status": "not_needed"
        if llm_local.enabled()
        else f"unavailable:{llm_local.status()['reason']}",
        "model": llm_local.model_name(),
    }
    if llm_local.enabled() and ask:
        outcome = llm_local.query_llm(text, ask)
        filled, rejected, conflicts = [], [], []
        for k in ask:
            raw = outcome["values"].get(k)
            if raw is None:
                continue
            accepted = llm_local.ground_value(k, raw, text)
            if accepted is None:
                rejected.append(k)  # hallucinated/ungrounded -> dropped
                continue
            if fields[k]["value"] is None:
                fields[k] = _field(accepted, 0.60, "llm_local")
                filled.append(k)
            elif str(fields[k]["value"]).lower() != str(accepted).lower():
                conflicts.append(k)  # rule value stays; human reviews
        llm_info = {
            "status": outcome["status"],
            "model": outcome.get("model"),
            "latency_ms": outcome.get("latency_ms"),
            "asked_fields": ask,
            "filled_fields": filled,
            "rejected_ungrounded_fields": rejected,
            "conflict_fields": conflicts,
        }
    result = {k: v["value"] for k, v in fields.items()}
    # Item rows are line_items, not dynamic fields ("Cleaning Kit K: 10"
    # from a flattened spreadsheet row must not duplicate as a field).
    item_names = [i["description"].lower() for i in items]
    result["extra_fields"] = {
        k: v
        for k, v in extract_extra_fields(text).items()
        if not any(k.lower() == n or k.lower().startswith(n + " ") for n in item_names)
    }
    # Dynamic schema: only fields this document actually has — present
    # structured fields plus its own extra label/value fields.
    result["fields"] = {
        **{k: v for k, v in result.items() if v is not None and k != "extra_fields"},
        **result["extra_fields"],
    }
    result["line_items"] = items
    result["_field_meta"] = fields
    result["_llm"] = llm_info
    return result

"""Free local LLM extraction fallback via Ollama (optional, guarded).

Rules first, LLM second: the deterministic regex layer extracts what it
can; a small local model (default ``qwen2.5:1.5b``, ~1 GB, CPU-only, no
paid API, no key) is asked **only** for fields the rules left null or
low-confidence — e.g. free-form/paragraph invoices with no labels.

Anti-hallucination guardrails (the point of this module):
- Temperature 0, strict JSON-only prompt: copy values exactly as written,
  ``null`` when absent, never calculate or invent.
- A returned value is accepted only if it is *grounded* in the source
  text: normalised string/number must literally appear in the document.
  Ungrounded values are rejected and recorded, never stored.
- The LLM never overwrites a rule-extracted value. If it disagrees with a
  low-confidence rule value, the rule value stays and the conflict is
  recorded so the record goes to manual review.
- Accepted values carry ``source="llm_local"`` and lower confidence
  (0.60) in ``_field_meta``, visible in API/UI, and still pass through
  the normal validation math afterwards.
- Disabled by default; timeout/unavailable degrades gracefully and the
  system works exactly as before without it.

Configuration (environment):
- ``LLM_FALLBACK=ollama`` enables (default ``disabled``).
- ``OLLAMA_HOST`` (default ``http://127.0.0.1:11434``; legacy
  ``OLLAMA_URL`` also accepted), ``OLLAMA_MODEL`` (default
  ``qwen2.5:1.5b``), ``LLM_TIMEOUT_SECONDS`` (default 60, CPU inference).
"""

import json
import logging
import os
import re
import time
import urllib.request

log = logging.getLogger("docintel.llm_local")

FIELD_TYPES = {
    "invoice_number": "string, copied exactly as written",
    "invoice_date": "string, the date exactly as written in the document",
    "supplier_name": "string, copied exactly as written",
    "customer_name": "string, copied exactly as written",
    "subtotal": "number",
    "tax": "number",
    "total": "number",
    "currency": "string, 3-letter currency code if stated",
}
NUMERIC = {"subtotal", "tax", "total"}
_SYMBOL_CURRENCY = {"৳": "BDT", "$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}

# Injectable transport for tests: fn(url, payload, timeout) -> response dict
_transport = None


def set_transport(fn) -> None:
    """Replace the HTTP transport (tests). ``None`` restores urllib."""
    global _transport
    _transport = fn


def enabled() -> bool:
    return os.getenv("LLM_FALLBACK", "disabled").strip().lower() == "ollama"


def model_name() -> str:
    return os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")


def _host() -> str:
    return (os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip(
        "/"
    )


def build_prompt(text: str, fields: list[str]) -> str:
    """Strict JSON-schema prompt (recorded in AI_DISCLOSURE.md)."""
    schema = {f: FIELD_TYPES.get(f, "string") for f in fields}
    return (
        "You extract invoice fields from a document. Reply with ONLY a JSON "
        "object, no explanation, with exactly these keys and types: "
        + json.dumps(schema)
        + ". Copy every value EXACTLY as it appears in the document text. "
        "If a field is not present in the text, use null. Never calculate, "
        "never guess, never invent a value that is not written in the text.\n\n"
        "Document text:\n---\n" + text[:6000] + "\n---"
    )


def _urllib_transport(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def query_llm(text: str, fields: list[str]) -> dict:
    """Ask the local model for ``fields``. Returns a status dict; never raises.

    ``{"status": disabled|unavailable|ok, "values": {...}, "latency_ms": …,
    "model": …}`` — values are raw model output, NOT yet grounded; callers
    must run them through :func:`ground_value`.
    """
    if not enabled() or not fields:
        return {"status": "disabled" if not enabled() else "not_needed", "values": {}}
    payload = {
        "model": model_name(),
        "prompt": build_prompt(text, fields),
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 512},
    }
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
    started = time.monotonic()
    try:
        transport = _transport or _urllib_transport
        body = transport(_host() + "/api/generate", payload, timeout)
        parsed = json.loads(body.get("response") or "{}")
        if not isinstance(parsed, dict):
            raise ValueError("model response is not a JSON object")
    except Exception as e:
        latency = round((time.monotonic() - started) * 1000, 1)
        log.warning("local LLM unavailable (%s) latency_ms=%s", type(e).__name__, latency)
        return {
            "status": "unavailable",
            "values": {},
            "latency_ms": latency,
            "model": model_name(),
            "error_code": "TIMEOUT" if isinstance(e, TimeoutError) else "UNAVAILABLE",
        }
    latency = round((time.monotonic() - started) * 1000, 1)
    values = {f: parsed.get(f) for f in fields}
    log.info("local LLM ok model=%s fields=%s latency_ms=%s", model_name(), fields, latency)
    return {"status": "ok", "values": values, "latency_ms": latency, "model": model_name()}


def _norm(s) -> str:
    """Lowercase alphanumeric-only normal form for grounding checks."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def _numbers_in(text: str) -> list[float]:
    out = []
    for tok in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text or ""):
        try:
            out.append(round(float(tok.replace(",", "")), 2))
        except ValueError:
            continue
    return out


def ground_value(field: str, value, text: str):
    """Return the accepted (normalised) value, or None if ungrounded.

    Grounding = the value literally appears in the source text:
    strings by alphanumeric-normalised substring, numbers by an equal
    numeric token, currency by code or its symbol, dates by the copied
    string (then ISO-normalised by the extraction layer's parser).
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if field in NUMERIC:
        from .extraction import _num

        num = _num(value)
        if num is None:
            return None
        return num if any(abs(num - n) <= 0.005 for n in _numbers_in(text)) else None
    if field == "currency":
        code = str(value).strip().upper()
        if code not in ("USD", "EUR", "GBP", "BDT", "INR"):
            return None
        symbol_present = any(sym in text for sym, c in _SYMBOL_CURRENCY.items() if c == code)
        return code if (code in text.upper() or symbol_present) else None
    if field == "invoice_date":
        from .extraction import _normalise_date

        raw = str(value).strip()
        iso = _normalise_date(raw)
        if iso is None:
            return None
        # Grounded if the copied form or its ISO form appears in the text.
        return iso if (_norm(raw) in _norm(text) or iso in text) else None
    # Plain string fields (names, invoice number): must appear in the text.
    cleaned = re.sub(r"\s+", " ", str(value)).strip(" ,|:-")
    if not cleaned or _norm(cleaned) not in _norm(text):
        return None
    if field == "invoice_number":
        cleaned = re.sub(r"^[1l](?=NV[-/])", "I", cleaned, flags=re.IGNORECASE)
    return cleaned

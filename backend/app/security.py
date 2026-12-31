"""Security guard layer: headers, host validation, redaction, CSV escaping.

Design stance (see SECURITY.md): NO access key/auth by default —
reviewers clone and run with zero credentials and zero hassle
(optional AUTH_ENABLED=1 + AUTH_API_KEY in main.py adds an API key for
real deployments). Guards (headers, host validation, upload
quarantine, CSV formula escaping, audit log, secret redaction) are
always on.
"""

import logging
import re

# ---------------------------------------------------------------- headers

_API_CSP = (
    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; sandbox"
)
_DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'"
)
_ORIGINAL_CSP = "default-src 'none'; sandbox"


def apply_security_headers(response, path: str, scheme: str, forwarded_proto: str | None):
    """Strict headers on every response. API JSON gets a deny-all CSP;
    only the Swagger docs page gets the narrow CDN allowance it needs."""
    h = response.headers
    h["X-Content-Type-Options"] = "nosniff"
    h["X-Frame-Options"] = "DENY"
    h["Referrer-Policy"] = "no-referrer"
    h["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
    h["Cross-Origin-Opener-Policy"] = "same-origin"
    h["Cross-Origin-Resource-Policy"] = "same-site"
    if path.startswith(("/docs", "/redoc")):
        h["Content-Security-Policy"] = _DOCS_CSP
    elif path.endswith("/original"):
        h["Content-Security-Policy"] = _ORIGINAL_CSP
    else:
        h["Content-Security-Policy"] = _API_CSP
    if scheme == "https" or (forwarded_proto or "").split(",")[0].strip() == "https":
        h["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if not path.startswith(("/docs", "/redoc", "/openapi")):
        # Document data is sensitive: never store in shared/browser caches.
        h["Cache-Control"] = "no-store"
    return response


def host_allowed(host_header: str | None, allowed: list[str]) -> bool:
    """Host-header validation (DNS-rebinding defence). ``*`` disables,
    for deployments behind a proxy that already validates Host."""
    if not allowed or "*" in allowed:
        return True
    host = (host_header or "").strip().lower()
    if host.startswith("["):  # IPv6 literal [::1]:8000
        host = host.split("]")[0] + "]"
    else:
        host = host.split(":")[0]
    return host in {a.lower() for a in allowed}


def client_ip(request, trust_proxy: bool) -> str:
    """Real client IP. X-Forwarded-For is honoured only when the operator
    explicitly trusts their reverse proxy (otherwise it is spoofable and
    would defeat rate limiting / lockout)."""
    if trust_proxy:
        xff = request.headers.get("x-forwarded-for")
        if xff:
            return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ------------------------------------------------------------ CSV export

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def csv_safe(value):
    """Neutralise spreadsheet formula injection (CSV injection).

    A cell starting with = + - @ (or tab/CR, or whitespace then one of
    those) is executed as a formula by Excel/Sheets; prefixing a single
    quote makes it inert text. Numbers pass through untouched.
    """
    if not isinstance(value, str) or not value:
        return value
    # SEC-03: "\n=cmd" and " -cmd" (whitespace then '-') also execute in
    # some spreadsheet apps; strip all leading whitespace incl. newlines
    # and check '-' too, not only =+@.
    stripped = value.lstrip(" \t\r\n")
    if value[0] in _FORMULA_PREFIXES or (stripped and stripped[0] in "=+@-"):
        return "'" + value
    return value


def csv_safe_row(row: dict) -> dict:
    return {k: csv_safe(v) for k, v in row.items()}


# ------------------------------------------------------------- log safety

_SECRET_PATTERNS = [
    re.compile(
        r"(?i)(x-api-key|api[_-]?key|authorization|bearer|token|secret|password)"
        r"(\s*[:=]\s*|\s+)([^\s,;\"']+)"
    ),
]


class RedactingFilter(logging.Filter):
    """Scrub configured secret values and key-shaped strings from logs."""

    def __init__(self, secret_values=()):
        super().__init__()
        self._values = [v for v in secret_values if v and len(v) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = msg
        for value in self._values:
            redacted = redacted.replace(value, "[REDACTED]")
        for pattern in _SECRET_PATTERNS:
            redacted = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", redacted)
        if redacted != msg:
            record.msg = redacted
            record.args = ()
        return True

"""Articul8 Bivia *choice* decision client (advisory second opinion only).

What Articul8 Bivia is — and is not
-----------------------------------
Bivia is a CHOICE decision API: ``POST /bivia/choice`` with
``{question, choices, allow_abstain}`` returns
``{value, probability, distribution, status, abstain}``. It is **not** a
general LLM and it cannot extract invoice fields. This project therefore
keeps the deterministic rule engine authoritative and uses Bivia only as an
advisory second opinion on routing/classification choices (see
``ai_decision.py``). An AI disagreement, abstention or low probability can
only *raise* a manual-review flag — it can never auto-approve a document
the rules flagged.

Configuration (environment only; the key is never in code/repo/logs):
- ``ARTICUL8_API_KEY``   — candidate's own key. Unset = layer disabled.
- ``ARTICUL8_ENABLED``   — "true"/"false" (default: true if a key is set).
- ``ARTICUL8_TIMEOUT_SECONDS`` — per-call timeout (default 5).
- ``ARTICUL8_BASE_URL``  — default ``https://api.articul8.ai``.
- ``ARTICUL8_MIN_PROBABILITY`` — advisory confidence threshold (default 0.60,
  read in ``ai_decision.py``).

Privacy: callers send only compact feature summaries (field presence,
validation error codes, totals consistency, OCR pass/confidence, duplicate
and cross-verify flags). Raw document text, names and invoice numbers are
never sent by default. This module never logs the API key or the question;
only decision kind, status and latency are logged.

Reliability: no retry loops. A small circuit breaker opens after repeated
failures so a down API cannot slow the pipeline; every failure degrades to
an ``unavailable``/``circuit_open`` result and processing continues on
rules alone.
"""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field

log = logging.getLogger("docintel.articul8")

DEFAULT_BASE_URL = "https://api.articul8.ai"
CHOICE_PATH = "/bivia/choice"


@dataclass
class ChoiceResult:
    """One Bivia choice outcome. ``status`` is one of:
    ok | abstain | disabled | unavailable | circuit_open."""

    status: str
    value: str | None = None
    probability: float | None = None
    distribution: dict = field(default_factory=dict)
    abstain: bool = False
    latency_ms: float | None = None
    error_code: str | None = None  # short code only, never upstream body/key

    def to_dict(self) -> dict:
        return asdict(self)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects on an authenticated request."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


def _urllib_transport(url: str, headers: dict, payload: dict, timeout: float):
    """Default transport. Returns (http_status, parsed_json_dict)."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode() or "{}")
    except urllib.error.HTTPError as e:  # body is NOT propagated/logged
        return e.code, {}


class Articul8Client:
    """Env-configured Bivia choice client with timeout + circuit breaker.

    ``transport`` is injectable for tests: a callable
    ``(url, headers, payload, timeout) -> (status, json_dict)``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        enabled: bool | None = None,
        timeout: float | None = None,
        base_url: str | None = None,
        transport=None,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
    ):
        self._api_key = api_key if api_key is not None else os.getenv("ARTICUL8_API_KEY", "")
        self.enabled = (
            enabled if enabled is not None else _env_bool("ARTICUL8_ENABLED", bool(self._api_key))
        )
        self.timeout = (
            timeout if timeout is not None else float(os.getenv("ARTICUL8_TIMEOUT_SECONDS", "5"))
        )
        self.base_url = (base_url or os.getenv("ARTICUL8_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self._transport = transport or _urllib_transport
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._failures = 0
        self._opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        """True when a key is present (value itself is never exposed)."""
        return bool(self._api_key)

    @property
    def active(self) -> bool:
        return self.enabled and self.configured

    def circuit_state(self) -> str:
        with self._lock:
            if self._opened_at is None:
                return "closed"
            if time.monotonic() - self._opened_at >= self.cooldown_seconds:
                return "half_open"
            return "open"

    def _record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_at = time.monotonic()

    def _record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None

    def choose(self, question: str, choices: list[str], kind: str = "choice") -> ChoiceResult:
        """Ask one choice question. Never raises; never retries."""
        if not self.active:
            return ChoiceResult(status="disabled", error_code="ARTICUL8_NOT_CONFIGURED")
        if self.circuit_state() == "open":
            log.warning("articul8 kind=%s status=circuit_open", kind)
            return ChoiceResult(status="circuit_open", error_code="CIRCUIT_OPEN")
        payload = {"question": question, "choices": choices, "allow_abstain": True}
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        started = time.monotonic()
        try:
            status, body = self._transport(
                self.base_url + CHOICE_PATH, headers, payload, self.timeout
            )
        except Exception as e:  # timeout / DNS / connection — degrade, don't retry
            latency = round((time.monotonic() - started) * 1000, 1)
            self._record_failure()
            code = "TIMEOUT" if isinstance(e, TimeoutError) else "UNAVAILABLE"
            log.warning(
                "articul8 kind=%s status=unavailable code=%s latency_ms=%s", kind, code, latency
            )
            return ChoiceResult(status="unavailable", latency_ms=latency, error_code=code)
        latency = round((time.monotonic() - started) * 1000, 1)
        if status != 200 or not isinstance(body, dict):
            self._record_failure()
            log.warning(
                "articul8 kind=%s status=unavailable http=%s latency_ms=%s", kind, status, latency
            )
            return ChoiceResult(
                status="unavailable", latency_ms=latency, error_code=f"HTTP_{status}"
            )
        self._record_success()
        abstain = bool(body.get("abstain"))
        value = body.get("value")
        probability = body.get("probability")
        try:
            probability = (
                max(0.0, min(1.0, float(probability))) if probability is not None else None
            )
        except (TypeError, ValueError):
            probability = None
        distribution = (
            body.get("distribution") if isinstance(body.get("distribution"), dict) else {}
        )
        if abstain or value is None:
            log.info("articul8 kind=%s status=abstain latency_ms=%s", kind, latency)
            return ChoiceResult(
                status="abstain",
                value=None,
                probability=probability,
                distribution=distribution,
                abstain=True,
                latency_ms=latency,
            )
        if value not in choices:
            log.warning("articul8 kind=%s status=unavailable code=INVALID_VALUE", kind)
            return ChoiceResult(
                status="unavailable", latency_ms=latency, error_code="INVALID_VALUE"
            )
        log.info(
            "articul8 kind=%s status=ok value=%s probability=%s latency_ms=%s",
            kind,
            value,
            probability,
            latency,
        )
        return ChoiceResult(
            status="ok",
            value=value,
            probability=probability,
            distribution=distribution,
            abstain=False,
            latency_ms=latency,
        )


_client: Articul8Client | None = None
_client_lock = threading.Lock()


def get_client() -> Articul8Client:
    """Process-wide client built from the environment (lazy)."""
    global _client
    with _client_lock:
        if _client is None:
            _client = Articul8Client()
        return _client


def set_client(client: Articul8Client | None) -> None:
    """Replace/reset the process-wide client (tests, config reload)."""
    global _client
    with _client_lock:
        _client = client

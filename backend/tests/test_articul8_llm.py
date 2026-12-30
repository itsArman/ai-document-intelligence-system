"""Articul8 Bivia advisory layer + free local LLM fallback tests.

All external calls are mocked (fake transports / stub clients) — no live
API, no real key, no Ollama server needed for this suite.
"""

import io
import json
import logging
import os
import sys
import tempfile
import time

os.environ.setdefault("DATABASE_PATH", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ.setdefault("UPLOAD_DIR", tempfile.mkdtemp())
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app import ai_decision, articul8_client, llm_local
from app.articul8_client import Articul8Client, ChoiceResult
from app.extraction import extract_invoice
from app.main import app
from app.validation import needs_review, validate
from fastapi.testclient import TestClient

client = TestClient(app)

CLEAN = """INVOICE
Invoice Number: INV-AI-{n}
Invoice Date: 2026-12-15
Supplier: Dhaka Traders Ltd
Customer: Care Home Services
Currency: USD
Widget A | 2 | 50.00 | 100.00
Widget B | 1 | 100.00 | 100.00
Subtotal: 200.00
Tax: 20.00
Total: 220.00"""


def upload_csv(text, name="inv.csv"):
    rows = "\n".join(f'"{line}"' if "," in line else line for line in text.splitlines())
    r = client.post(
        "/documents/upload",
        files=[("files", (name, io.BytesIO(rows.encode()), "text/csv"))],
    )
    assert r.status_code == 202, r.text
    doc_id = r.json()["documents"][0]["id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        doc = client.get(f"/documents/{doc_id}").json()
        if doc["status"] in ("completed", "failed"):
            return doc
        time.sleep(0.3)
    raise AssertionError("document did not finish")


class StubBivia:
    """Stub advisory client: canned ChoiceResult per decision kind."""

    active = True
    configured = True

    def __init__(self, routing, doctype=None, candidate=None):
        self.routing = routing
        self.doctype = doctype or ChoiceResult("ok", "INVOICE", 0.95, {"INVOICE": 0.95})
        self.candidate = candidate

    def circuit_state(self):
        return "closed"

    def choose(self, question, choices, kind="choice"):
        return {"routing": self.routing, "document_type": self.doctype}.get(
            kind, self.candidate or ChoiceResult("abstain", None, None, {}, abstain=True)
        )


@pytest.fixture(autouse=True)
def reset_clients():
    yield
    articul8_client.set_client(None)
    llm_local.set_transport(None)


# ---------------------------------------------------------- Bivia client
def test_bivia_client_ok_and_key_never_logged(caplog):
    seen = {}

    def transport(url, headers, payload, timeout):
        seen.update(url=url, headers=headers, payload=payload, timeout=timeout)
        return 200, {
            "value": "AUTO_APPROVE",
            "probability": 0.93,
            "distribution": {"AUTO_APPROVE": 0.93, "MANUAL_REVIEW": 0.07},
            "status": "ok",
            "abstain": False,
        }

    c = Articul8Client(api_key="test-key-not-real", transport=transport)
    with caplog.at_level(logging.DEBUG):
        r = c.choose("route?", ai_decision.ROUTING_CHOICES, kind="routing")
    assert r.status == "ok" and r.value == "AUTO_APPROVE" and r.probability == 0.93
    assert seen["url"].endswith("/bivia/choice") and seen["payload"]["allow_abstain"] is True
    assert "test-key-not-real" not in caplog.text
    assert "test-key-not-real" not in json.dumps(r.to_dict())


def test_bivia_client_disabled_without_key_makes_no_call():
    calls = []
    c = Articul8Client(api_key="", transport=lambda *a: calls.append(a) or (200, {}))
    r = c.choose("q", ["A", "B"])
    assert r.status == "disabled" and calls == [] and not c.active


def test_bivia_client_abstain_timeout_and_circuit_breaker():
    abstain = Articul8Client(
        api_key="k",
        transport=lambda *a: (200, {"value": None, "abstain": True, "status": "abstain"}),
    )
    r = abstain.choose("q", ["A", "B"])
    assert r.status == "abstain" and r.abstain and r.value is None

    def boom(*a):
        raise TimeoutError("slow")

    c = Articul8Client(api_key="k", transport=boom, failure_threshold=3)
    for _ in range(3):
        r = c.choose("q", ["A", "B"])
        assert r.status == "unavailable" and r.error_code == "TIMEOUT"
    r = c.choose("q", ["A", "B"])  # circuit open: no further call, no retry loop
    assert r.status == "circuit_open" and c.circuit_state() == "open"


# ------------------------------------------------------- decision routing
def _decide(stub, text, rule_manual=False):
    result = extract_invoice(text)
    errors = validate(result, set())
    return ai_decision.run_ai_decisions(stub, result, errors, {"method": "csv"}, text, rule_manual)


def test_ai_agreement_does_not_raise_review():
    stub = StubBivia(ChoiceResult("ok", "AUTO_APPROVE", 0.95, {}))
    d = _decide(stub, CLEAN.format(n="AGR"))
    assert d["routing"]["agreement"] is True and d["manual_review_raised"] is False


def test_ai_disagreement_abstain_and_low_probability_raise_review():
    disagree = StubBivia(ChoiceResult("ok", "MANUAL_REVIEW", 0.9, {}))
    d = _decide(disagree, CLEAN.format(n="DIS"))
    assert d["routing"]["agreement"] is False and d["manual_review_raised"] is True

    abstain = StubBivia(ChoiceResult("abstain", None, None, {}, abstain=True))
    assert _decide(abstain, CLEAN.format(n="ABS"))["manual_review_raised"] is True

    low = StubBivia(ChoiceResult("ok", "AUTO_APPROVE", 0.40, {}))
    d = _decide(low, CLEAN.format(n="LOW"))
    assert d["routing"]["low_probability"] is True and d["manual_review_raised"] is True


def test_ai_never_clears_rule_failure():
    # Rules flag it; AI says approve -> disagreement, review stays raised.
    bad = "Invoice Number: INV-AI-BAD\nSubtotal: 100.00\nTax: 10.00\nTotal: 999.00"
    stub = StubBivia(ChoiceResult("ok", "AUTO_APPROVE", 0.99, {}))
    d = _decide(stub, bad, rule_manual=True)
    assert d["rule_verdict"] == "MANUAL_REVIEW" and d["manual_review_raised"] is True


def test_ai_document_type_other_raises_and_candidate_is_advisory_only():
    stub = StubBivia(
        ChoiceResult("ok", "AUTO_APPROVE", 0.95, {}),
        doctype=ChoiceResult("ok", "OTHER", 0.9, {}),
    )
    assert _decide(stub, CLEAN.format(n="OTH"))["manual_review_raised"] is True

    text = CLEAN.format(n="CND") + "\nAmount Payable: 220.00\nBalance Due: 120.00"
    stub2 = StubBivia(
        ChoiceResult("ok", "AUTO_APPROVE", 0.95, {}),
        candidate=ChoiceResult("ok", "CANDIDATE_B", 0.9, {}),
    )
    result = extract_invoice(text)
    d = ai_decision.run_ai_decisions(stub2, result, validate(result, set()), {}, text, False)
    sugg = d["total_candidate_suggestion"]
    assert sugg["advisory_only"] is True and sugg["applied"] is False
    assert result["total"] == 220.0  # extracted total untouched by AI pick


def test_ai_feature_summary_contains_no_raw_identifiers():
    text = CLEAN.format(n="PRIV")
    result = extract_invoice(text)
    summary = ai_decision.build_feature_summary(result, [], {"method": "csv"}, text)
    blob = json.dumps(summary)
    assert "Dhaka Traders" not in blob and "INV-AI-PRIV" not in blob and "220" not in blob
    assert summary["totals_math_consistent"] is True


# ------------------------------------------------------------- integration
def test_upload_persists_ai_decision_and_stats():
    articul8_client.set_client(
        StubBivia(ChoiceResult("ok", "AUTO_APPROVE", 0.95, {"AUTO_APPROVE": 0.95}))
    )
    doc = upload_csv(CLEAN.format(n="INT1"))
    assert doc["status"] == "completed" and doc["manual_review"] is False
    ai = doc["ai_decision"]
    assert ai["status"] == "ok" and ai["routing"]["value"] == "AUTO_APPROVE"
    assert ai["document_type"]["value"] == "INVOICE" and ai["advisory"] is True
    stats = client.get("/stats").json()
    assert stats["ai"]["decisions"] >= 1 and stats["ai"]["ai_agreement_rate"] is not None
    history = client.get(f"/documents/{doc['id']}/history").json()["history"]
    assert any(h["event"] == "ai_decision" for h in history)


def test_upload_ai_disagreement_flags_manual_review():
    articul8_client.set_client(StubBivia(ChoiceResult("ok", "REJECT_DOCUMENT", 0.9, {})))
    doc = upload_csv(CLEAN.format(n="INT2"))
    assert doc["manual_review"] is True
    assert doc["ai_decision"]["manual_review_raised"] is True


def test_upload_ai_disabled_by_default_rules_still_work(monkeypatch):
    monkeypatch.delenv("ARTICUL8_API_KEY", raising=False)
    articul8_client.set_client(Articul8Client(api_key=""))
    doc = upload_csv(CLEAN.format(n="INT3"))
    assert doc["status"] == "completed" and doc["manual_review"] is False
    assert doc["ai_decision"]["status"] == "disabled"
    health = client.get("/health").json()
    assert health["articul8_enabled"] is False and health["articul8_configured"] is False


# --------------------------------------------------------- local LLM guard
FREE_FORM = (
    "Dhaka Traders Ltd supplied goods to Care Home Services. The amount owed "
    "comes to 220.00 in USD, including 20.00 tax on a 200.00 subtotal. "
    "Reference INV-FF-1 dated 2026-12-15."
)


def _fake_llm(values):
    def transport(url, payload, timeout):
        assert payload["options"]["temperature"] == 0
        return {"response": json.dumps(values)}

    return transport


def test_llm_grounded_fill_free_form(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "ollama")
    llm_local.set_transport(
        _fake_llm(
            {
                "invoice_number": "INV-FF-1",
                "supplier_name": "Dhaka Traders Ltd",
                "customer_name": "Care Home Services",
                "subtotal": 200.00,
                "tax": 20.00,
                "total": 220.00,
            }
        )
    )
    r = extract_invoice(FREE_FORM)
    assert r["supplier_name"] == "Dhaka Traders Ltd" and r["total"] == 220.0
    assert r["_field_meta"]["total"]["source"] == "llm_local"
    assert r["_field_meta"]["total"]["confidence"] == 0.60
    assert set(r["_llm"]["filled_fields"]) >= {"supplier_name", "total"}
    assert validate(r, set()) == []


def test_llm_ungrounded_value_rejected(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "ollama")
    llm_local.set_transport(_fake_llm({"supplier_name": "Invented Corp Ltd", "total": 555.55}))
    r = extract_invoice(FREE_FORM)
    assert r["supplier_name"] is None and r["total"] is None  # never invented
    assert set(r["_llm"]["rejected_ungrounded_fields"]) == {"supplier_name", "total"}


def test_llm_never_overwrites_rule_value_conflict_flags_review(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "ollama")
    text = (
        "Invoice Number: INV-CF-1\nInvoice Date: 2026-12-15\n"
        "Supplier: Dhaka Traders Ltd\nSubtotal: 200.00\nTax: 20.00\n"
        "Amount Payable: 220.00"
    )
    # total via synonym label (confidence 0.85) -> LLM asked; it suggests the
    # grounded-but-wrong 200.00. Rule value must stay, conflict -> review.
    llm_local.set_transport(_fake_llm({"total": 200.00, "customer_name": None}))
    r = extract_invoice(text)
    assert r["total"] == 220.0
    assert r["_llm"]["conflict_fields"] == ["total"]
    assert needs_review(r, validate(r, set())) is True


def test_llm_timeout_graceful_and_disabled(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK", "ollama")

    def boom(url, payload, timeout):
        raise TimeoutError("cpu slow")

    llm_local.set_transport(boom)
    r = extract_invoice(FREE_FORM)
    assert r["_llm"]["status"] == "unavailable" and r["total"] is None

    monkeypatch.setenv("LLM_MODE", "off")  # explicit off: never calls the model
    llm_local.set_transport(_fake_llm({"total": 220.00}))
    r2 = extract_invoice(FREE_FORM)
    assert r2["_llm"]["status"] == "unavailable:off" and r2["total"] is None

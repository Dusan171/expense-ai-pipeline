"""Gemini client, answer validation and pipeline behaviour, without network access."""

import json
from decimal import Decimal
from pathlib import Path

import pytest
import requests

from expense_pipeline.extraction import Extractor
from expense_pipeline.gemini import (
    ConfigurationError, DailyQuotaExceeded, GeminiClient, ModelError, RateLimiter,
)
from expense_pipeline.loaders import load_policy
from expense_pipeline.models import Claim, Decision
from expense_pipeline.pipeline import run

ROOT = Path(__file__).resolve().parent.parent
POLICY = load_policy(ROOT / "policy.json")
DOCUMENTS = ROOT / "data" / "documents"
CLAIM = Claim(
    "38", "Luka", "2026-12-04", Decimal("12.00"), "Monthly license", "document_156.pdf"
)
ANSWER = {
    "vendor": "CloudNote Ltd", "document_number": "40597/2026", "document_date": "2026-12-04",
    "document_time": None, "is_credit_note": False, "currency": "EUR", "total": 12.0,
    "line_items": [{
        "description": "CloudNote Pro plan", "amount": 12.0, "category": "software",
        "is_alcohol": False, "is_personal": False, "nights": None, "transport_type": None,
    }],
    "summary": "Monthly software license from CloudNote", "with_client": False,
    "client_name": None, "purpose": "business", "purpose_explanation": "Work software.",
    "description_matches": True, "mismatch_explanation": None,
}


def response(status, body, headers=None):
    fake = requests.Response()
    fake.status_code = status
    fake._content = json.dumps(body).encode()
    fake.headers.update(headers or {})
    return fake


OK = response(200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})


def client_with(monkeypatch, outcomes):
    """Client whose requests return the given responses or raise the given errors, in order."""
    waits, bodies = [], []
    client = GeminiClient("key", "model", RateLimiter(1e9), max_attempts=4, sleep=waits.append)
    remaining = iter(outcomes)

    def post(url, json, timeout):
        bodies.append(json)
        outcome = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(client._session, "post", post)
    return client, waits, bodies


def test_temporary_errors_are_retried(monkeypatch):
    outcomes = [response(503, {}), requests.ConnectionError(), requests.Timeout(), OK]
    client, waits, _ = client_with(monkeypatch, outcomes)
    assert client.generate_json("s", "p", {}) == "{}"
    assert len(waits) == 3 and waits == sorted(waits)


def test_the_delay_requested_by_the_server_is_respected(monkeypatch):
    limited = response(429, {"error": {"details": [{"retryDelay": "37s"}]}})
    client, waits, _ = client_with(monkeypatch, [limited, OK])
    client.generate_json("s", "p", {})
    assert waits[0] >= 37


def test_gives_up_after_the_last_attempt(monkeypatch):
    client, _, _ = client_with(monkeypatch, [response(503, {})] * 4)
    with pytest.raises(ModelError):
        client.generate_json("s", "p", {})


def test_daily_quota_is_not_retried(monkeypatch):
    violation = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
    body = {"error": {"details": [{"violations": [violation]}]}}
    client, waits, _ = client_with(monkeypatch, [response(429, body)])
    with pytest.raises(DailyQuotaExceeded):
        client.generate_json("s", "p", {})
    assert waits == []


def test_wrong_key_stops_the_run(monkeypatch):
    body = {"error": {"message": "API key not valid. Please pass a valid API key."}}
    client, _, _ = client_with(monkeypatch, [response(400, body)])
    with pytest.raises(ConfigurationError):
        client.generate_json("s", "p", {})


def test_works_with_a_model_that_refuses_the_schema(monkeypatch):
    refused = response(400, {"error": {"message": "Unsupported response schema"}})
    client, _, bodies = client_with(monkeypatch, [refused, OK])
    assert client.generate_json("s", "p", {}) == "{}"
    assert "responseSchema" in bodies[0]["generationConfig"]
    assert "responseSchema" not in bodies[1]["generationConfig"]


def test_rate_limiter_spaces_out_requests():
    now, waits = [0.0], []

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(12, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
    assert waits == [5.0, 5.0]


class FakeModel:
    model = "fake"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def generate_json(self, system, prompt, schema):
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, str) else json.dumps(answer)


def test_wrong_answers_are_sent_back_with_the_reason(tmp_path):
    model = FakeModel("not json", {**ANSWER, "total": 99}, ANSWER)
    report = run([CLAIM], DOCUMENTS, Extractor(model, POLICY, tmp_path), POLICY)
    assert report.results[0].decision is Decision.APPROVED
    assert "prints a total of 12.00" in model.prompts[2]


def test_finished_claims_come_from_the_cache(tmp_path):
    model = FakeModel(ANSWER)
    first = run([CLAIM], DOCUMENTS, Extractor(model, POLICY, tmp_path), POLICY)
    second = run([CLAIM], DOCUMENTS, Extractor(model, POLICY, tmp_path), POLICY)
    assert first.results == second.results and len(model.prompts) == 1


def test_one_failed_claim_does_not_stop_the_run():
    missing = Claim("1", "Ana", "2026-12-01", Decimal("5"), "Lunch", "missing.pdf")
    failing = Claim("2", "Ana", "2026-12-01", Decimal("60"), "misc", "document_183.pdf")
    model = FakeModel(ModelError("HTTP 503"), ANSWER)
    report = run([missing, failing, CLAIM], DOCUMENTS, Extractor(model, POLICY, None), POLICY)
    assert [r.decision.value for r in report.results] == [
        "MANUAL_REVIEW", "MANUAL_REVIEW", "APPROVED",
    ]
    assert report.results[1].amount_eur == Decimal("60.00")
    assert set(report.failures) == {"1", "2"}

"""Small Gemini REST client with rate limiting and retries."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60.0


class ModelError(Exception):
    """This request failed, but other requests may still work."""


class DailyQuotaExceeded(ModelError):
    """The daily request quota is used up, so further calls are pointless."""


class ConfigurationError(Exception):
    """The key or the model name is wrong. Every call would fail."""


class RateLimiter:
    """Keeps a minimum interval between requests, retries included."""

    def __init__(
        self,
        requests_per_minute: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._interval = 60.0 / requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._next_allowed = 0.0

    def wait(self) -> None:
        delay = self._next_allowed - self._clock()
        if delay > 0:
            self._sleep(delay)
        self._next_allowed = self._clock() + self._interval


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        limiter: RateLimiter,
        max_attempts: int = 6,
        timeout: float = 60.0,
        base_url: str = BASE_URL,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self._limiter = limiter
        self._max_attempts = max_attempts
        self._timeout = timeout
        self._url = f"{base_url}/models/{model}:generateContent"
        self._sleep = sleep
        self._session = requests.Session()
        # The key goes in a header, so it never shows up in URLs or error messages.
        self._session.headers["x-goog-api-key"] = api_key
        self._use_schema = True

    def generate_json(self, system: str, prompt: str, schema: dict[str, Any]) -> str:
        """Return the model's JSON answer as text. Temporary errors are retried."""
        last_problem = "no attempt made"
        for attempt in range(1, self._max_attempts + 1):
            self._limiter.wait()
            try:
                response = self._session.post(
                    self._url, json=self._body(system, prompt, schema), timeout=self._timeout
                )
            except (requests.ConnectionError, requests.Timeout) as error:
                last_problem = type(error).__name__
                self._back_off(attempt, last_problem, None)
                continue
            except requests.RequestException as error:
                raise ModelError(f"request failed: {type(error).__name__}") from error

            if response.status_code == 200:
                try:
                    return _answer_text(response)
                except ModelError as error:
                    last_problem = str(error)
                    self._back_off(attempt, last_problem, None)
                    continue

            message = _error_message(response)
            if response.status_code == 429 and _is_daily_quota(response):
                raise DailyQuotaExceeded(message)
            if response.status_code in RETRYABLE_STATUS:
                last_problem = f"HTTP {response.status_code}"
                self._back_off(attempt, last_problem, _server_delay(response))
                continue
            if response.status_code == 400 and self._use_schema and "api key" not in message.lower():
                # Some models refuse the optional settings. The JSON schema is also in the
                # prompt and every answer is validated, so the call still works without them.
                logger.warning("Model refused the structured output settings: %s", message)
                self._use_schema = False
                last_problem = message
                continue
            if response.status_code in {400, 401, 403, 404}:
                raise ConfigurationError(f"HTTP {response.status_code}: {message}")
            raise ModelError(f"HTTP {response.status_code}: {message}")
        raise ModelError(f"gave up after {self._max_attempts} attempts, last problem: {last_problem}")

    def _body(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        config: dict[str, Any] = {"responseMimeType": "application/json"}
        if self._use_schema:
            config |= {"responseSchema": schema, "temperature": 0}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }

    def _back_off(self, attempt: int, problem: str, server_delay: float | None) -> None:
        if attempt >= self._max_attempts:
            return
        delay = min(2.0**attempt + random.uniform(0, 1), MAX_BACKOFF_SECONDS)
        if server_delay is not None:
            delay = max(delay, min(server_delay + 1, MAX_BACKOFF_SECONDS * 2))
        logger.warning(
            "Temporary problem (%s), attempt %d of %d, retrying in %.0f s",
            problem, attempt, self._max_attempts, delay,
        )
        self._sleep(delay)


def _error_body(response: requests.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError:
        return {}
    error = body.get("error") if isinstance(body, dict) else None
    return error if isinstance(error, dict) else {}


def _error_message(response: requests.Response) -> str:
    return str(_error_body(response).get("message") or response.reason or "unknown error")


def _error_details(response: requests.Response) -> list[dict[str, Any]]:
    return [d for d in _error_body(response).get("details") or [] if isinstance(d, dict)]


def _is_daily_quota(response: requests.Response) -> bool:
    return any(
        "PerDay" in str(violation.get("quotaId", ""))
        for detail in _error_details(response)
        for violation in detail.get("violations") or []
        if isinstance(violation, dict)
    )


def _server_delay(response: requests.Response) -> float | None:
    """Delay the server asks for, from Retry-After or Google's RetryInfo detail."""
    candidates = [response.headers.get("Retry-After", "")]
    candidates += [str(detail.get("retryDelay", "")) for detail in _error_details(response)]
    for value in candidates:
        match = re.fullmatch(r"(\d+(?:\.\d+)?)s?", value.strip())
        if match:
            return float(match.group(1))
    return None


def _answer_text(response: requests.Response) -> str:
    try:
        parts = response.json()["candidates"][0]["content"]["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought"))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise ModelError("the model returned no answer") from error
    if not text.strip():
        raise ModelError("the model returned an empty answer")
    return text

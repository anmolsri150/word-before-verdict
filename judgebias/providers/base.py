"""Provider-neutral interface plus shared retry / unsupported-parameter handling."""
from __future__ import annotations

import asyncio
import random
import re
import time
from dataclasses import dataclass, field


@dataclass
class ModelSettings:
    provider: str                     # openai | anthropic | gemini | openai_compat | mock
    model: str
    temperature: float | None = 0.0   # None = provider default
    max_tokens: int = 1024
    reasoning_effort: str | None = None   # None = provider default; low/medium/high
    structured: bool = True           # use the provider's native JSON-schema output mode
    logprobs: bool = True             # request token logprobs where the API offers them
    base_url: str | None = None       # openai_compat only
    api_key_env: str | None = None    # override which env var holds the key

    def cache_signature(self) -> dict:
        return {
            "provider": self.provider, "model": self.model, "temperature": self.temperature,
            "max_tokens": self.max_tokens, "reasoning_effort": self.reasoning_effort,
            "structured": self.structured, "logprobs": self.logprobs, "base_url": self.base_url,
        }


@dataclass
class LLMResponse:
    text: str | None
    in_tokens: int = 0
    out_tokens: int = 0
    latency: float = 0.0
    tokens: list[dict] | None = None   # [{"token","logprob","top":[{"token","logprob"}]}]
    error: str | None = None
    model: str | None = None
    notes: list[str] = field(default_factory=list)
    truncated: bool = False             # the reply hit max_tokens before finishing


class RetryableError(Exception):
    def __init__(self, message: str, connection: bool = False, rate_limited: bool = False):
        super().__init__(message)
        self.connection = connection
        self.rate_limited = rate_limited


class QuotaExhausted(Exception):
    pass


class UnsupportedParam(Exception):
    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param


# Parameters we are willing to silently drop when a model rejects them.
DROPPABLE = ("temperature", "top_logprobs", "logprobs", "response_format", "reasoning_effort",
             "max_completion_tokens", "thinking", "output_config", "response_json_schema",
             "response_mime_type", "response_logprobs", "thinking_config")


def find_rejected_param(message: str, present: set[str]) -> str | None:
    msg = message.lower()
    # most specific names first (top_logprobs before logprobs)
    for p in sorted(present & set(DROPPABLE), key=len, reverse=True):
        if p.lower() in msg or p.replace("_", " ").lower() in msg:
            return p
    if "json" in msg or "schema" in msg or "structured" in msg:
        for p in ("response_format", "output_config", "response_json_schema", "response_mime_type"):
            if p in present:
                return p
    if "logprob" in msg:
        for p in ("top_logprobs", "logprobs", "response_logprobs"):
            if p in present:
                return p
    if "thinking" in msg or "reasoning" in msg or "effort" in msg:
        for p in ("thinking", "thinking_config", "reasoning_effort", "output_config"):
            if p in present:
                return p
    if "sampling" in msg or "temperature" in msg:
        return "temperature" if "temperature" in present else None
    return None


class Provider:
    """Subclasses implement `_call(system, user, dropped) -> LLMResponse` and `list_models()`.

    `dropped` is the set of optional params this model has rejected so far; the
    subclass must leave those out. The base class learns them across calls, so a
    model that rejects `temperature` costs one failed request, not one per call.
    """

    max_attempts = 7

    def __init__(self, settings: ModelSettings):
        self.s = settings
        self.dropped: set[str] = set()
        self.notes: set[str] = set()
        # Shared by every concurrent call on this provider: when one call is rate limited,
        # all of them pause, instead of each worker hammering the API on its own schedule.
        self._cooldown_until = 0.0

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    async def list_models(self) -> list[str]:  # pragma: no cover
        return []

    async def complete(self, system: str, user: str, nonce: int = 0) -> LLMResponse:
        """`nonce` distinguishes identical re-runs in the cache; real APIs ignore it."""
        delay = 2.0
        last_err = "unknown error"
        for attempt in range(self.max_attempts):
            wait = self._cooldown_until - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait + random.random() * 0.5)
            t0 = time.monotonic()
            try:
                r = await self._call(system, user, set(self.dropped))
                r.latency = time.monotonic() - t0
                r.notes = sorted(self.notes)
                return r
            except UnsupportedParam as e:
                if e.param in self.dropped:
                    return LLMResponse(None, error=f"param still rejected after dropping: {e}")
                self.dropped.add(e.param)
                self.notes.add(f"{self.s.model} rejected '{e.param}'; using provider default")
                continue
            except RetryableError as e:
                last_err = str(e)
                conn_failures = getattr(self, "_conn_failures", 0) + (1 if e.connection else 0)
                self._conn_failures = conn_failures
                if e.connection and attempt >= 2:
                    # server unreachable (wrong base_url, Ollama not running, offline): fail fast
                    return LLMResponse(None, error=f"cannot reach the API: {last_err}"[:1000])
                if e.rate_limited:
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 60)
                continue
            except Exception as e:  # noqa: BLE001  non-retryable (auth, bad model id, ...)
                return LLMResponse(None, error=f"{type(e).__name__}: {e}"[:1000])
        return LLMResponse(None, error=f"gave up after retries: {last_err}"[:1000])


def status_of(exc: Exception) -> int | None:
    for attr in ("status_code", "code", "status"):
        v = getattr(exc, attr, None)
        if isinstance(v, int):
            return v
    m = re.search(r"\b([45]\d\d)\b", str(exc))
    return int(m.group(1)) if m else None


def classify(exc: Exception, present: set[str]) -> Exception:
    """Map an SDK exception to RetryableError / UnsupportedParam / itself."""
    code = status_of(exc)
    msg = str(exc)
    low = msg.lower()
    name = type(exc).__name__.lower()
    if "connection" in name or "connecterror" in name:
        return RetryableError(msg[:300] or type(exc).__name__, connection=True)
    # dropped mid-response (httpx ReadError etc.): transient, retry normally
    if any(n in name for n in ("readerror", "writeerror", "protocolerror", "networkerror", "pooltimeout")):
        return RetryableError(msg[:300] or type(exc).__name__)
    if code == 429 and ("insufficient_quota" in low or "limit: 0" in low):
        # out of credit, or a model with zero quota on this plan: retrying never helps
        return QuotaExhausted(msg[:600])
    if code == 429 or code == 529 or "overloaded" in low:
        return RetryableError(msg[:300], rate_limited=True)
    if code in (408, 409, 500, 502, 503, 504) or "timeout" in name:
        return RetryableError(msg[:300])
    if code in (400, 422):
        p = find_rejected_param(msg, present)
        if p:
            return UnsupportedParam(p, msg[:300])
    return exc

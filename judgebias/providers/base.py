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
    rpm: int | None = None            # client-side limit: requests per minute (None = no limit)
    tpm: int | None = None            # client-side limit: input tokens per minute (None = no limit)
    otpm: int | None = None           # client-side limit: output tokens per minute (None = no limit)
    extra_body: dict | None = None    # openai / openai_compat: extra JSON merged into every request
                                      # (e.g. OpenRouter provider routing)
    thinking: bool | None = None      # None = provider default; True / False switches reasoning on / off
    thinking_max_tokens: int = 8192   # output budget while thinking is on: reasoning tokens count against
                                      # max output tokens, so a small budget cuts the reply off before its JSON

    def effective_max_tokens(self) -> int:
        """Output token budget actually requested: raised to thinking_max_tokens when thinking is on."""
        return max(self.max_tokens, self.thinking_max_tokens) if self.thinking else self.max_tokens

    def cache_signature(self) -> dict:
        sig = {
            "provider": self.provider, "model": self.model, "temperature": self.temperature,
            "max_tokens": self.max_tokens, "reasoning_effort": self.reasoning_effort,
            "structured": self.structured, "logprobs": self.logprobs, "base_url": self.base_url,
        }
        if self.extra_body:   # only when set, so every existing cache key stays valid
            sig["extra_body"] = self.extra_body
        if self.thinking is not None:   # likewise: unset keeps every existing cache key
            sig["thinking"] = self.thinking
            if self.thinking:
                sig["thinking_max_tokens"] = self.thinking_max_tokens
        return sig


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
    reasoning: str | None = None        # the model's reasoning ("thinking") trace, when the API returns one


def split_think_tags(text: str | None) -> tuple[str | None, str | None]:
    """Servers that inline reasoning as <think>...</think> before the answer: return (answer, reasoning)."""
    if not text or "<think>" not in text:
        return text, None
    m = re.search(r"<think>(.*?)(</think>|$)", text, re.S)
    reasoning = m.group(1).strip() if m else None
    answer = text[m.end():].strip() if m and m.group(2) else ""
    return answer or None, reasoning


class RetryableError(Exception):
    def __init__(self, message: str, connection: bool = False, rate_limited: bool = False,
                 concurrency: bool = False):
        super().__init__(message)
        self.connection = connection
        self.rate_limited = rate_limited
        self.concurrency = concurrency   # too many requests in flight at once (not a per-minute limit)


class QuotaExhausted(Exception):
    pass


class UnsupportedParam(Exception):
    def __init__(self, param: str, message: str):
        super().__init__(message)
        self.param = param


# Parameters we are willing to silently drop when a model rejects them.
DROPPABLE = ("system_instruction", "temperature", "top_logprobs", "logprobs", "response_format", "reasoning_effort",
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
    if ("developer instruction" in msg or "system instruction" in msg) and "system_instruction" in present:
        return "system_instruction"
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


class RateLimiter:
    """Sliding 60-second window over requests, input tokens and output tokens, shared by all
    concurrent calls. Anthropic and Gemini meter input and output tokens separately.

    Tokens are reserved from an estimate before the call (prompt chars / 3 for input, a reply
    allowance for output) and corrected to the real counts afterwards, so a limit like 30
    requests and 16K tokens per minute is respected instead of discovered via 429s.
    """

    def __init__(self, rpm: int | None, tpm: int | None, otpm: int | None = None):
        self.rpm, self.tpm, self.otpm = rpm, tpm, otpm
        self.events: list[list[float]] = []   # [timestamp, input tokens, output tokens]
        self.lock = asyncio.Lock()

    async def acquire(self, est_in: int, est_out: int = 0) -> list[float]:
        # a single huge prompt must still be admissible
        if self.tpm:
            est_in = min(est_in, self.tpm)
        if self.otpm:
            est_out = min(est_out, self.otpm)
        async with self.lock:
            while True:
                now = time.monotonic()
                self.events = [e for e in self.events if now - e[0] < 60]
                used_in = sum(e[1] for e in self.events)
                used_out = sum(e[2] for e in self.events)
                if ((not self.rpm or len(self.events) < self.rpm)
                        and (not self.tpm or used_in + est_in <= self.tpm)
                        and (not self.otpm or used_out + est_out <= self.otpm)):
                    ev = [now, float(est_in), float(est_out)]
                    self.events.append(ev)
                    return ev
                await asyncio.sleep(max(0.05, 60 - (now - self.events[0][0])) if self.events else 0.05)


class ConcurrencyGate:
    """Caps requests in flight, learning the cap from the API.

    Some APIs limit how many requests an organization may have open at once (Anthropic:
    "Number of concurrent requests ... has exceeded your organization's limit"), separately
    from the per-minute limits and without publishing the number. The gate starts open; each
    such rejection lowers the cap to 3/4 of what was in flight, and every `cap` successes in a
    row at full load raise it by one, so it settles just under the real limit instead of hammering it."""

    def __init__(self, ceiling: int | None = None):
        self.limit: int | None = None
        self.ceiling = ceiling
        self.inflight = 0
        self.streak = 0
        self.cond = asyncio.Condition()

    async def acquire(self) -> None:
        async with self.cond:
            await self.cond.wait_for(lambda: self.limit is None or self.inflight < self.limit)
            self.inflight += 1

    async def release(self, ok: bool) -> None:
        async with self.cond:
            saturated = self.limit is not None and self.inflight >= self.limit
            self.inflight -= 1
            # only a success at full load is evidence that the cap could be higher
            if ok and saturated:
                self.streak += 1
                if self.streak >= self.limit and (self.ceiling is None or self.limit < self.ceiling):
                    self.limit += 1
                    self.streak = 0
            self.cond.notify_all()

    def shrink(self) -> int:
        """Called by a request the API just rejected for concurrency (still counted in flight)."""
        new = max(1, (self.inflight * 3) // 4)
        self.limit = new if self.limit is None else max(1, min(self.limit - 1, new))
        self.streak = 0
        return self.limit


class Provider:
    """Subclasses implement `_call(system, user, dropped) -> LLMResponse` and `list_models()`.

    `dropped` is the set of optional params this model has rejected so far; the
    subclass must leave those out. The base class learns them across calls, so a
    model that rejects `temperature` costs one failed request, not one per call.
    """

    max_attempts = 7
    max_concurrency_retries = 60   # "too many at once" rejections are free to retry: nothing was processed

    def __init__(self, settings: ModelSettings):
        self.s = settings
        self.dropped: set[str] = set()
        self.notes: set[str] = set()
        # Shared by every concurrent call on this provider: when one call is rate limited,
        # all of them pause, instead of each worker hammering the API on its own schedule.
        self._cooldown_until = 0.0
        self.limiter = (RateLimiter(settings.rpm, settings.tpm, settings.otpm)
                        if (settings.rpm or settings.tpm or settings.otpm) else None)
        self.gate = ConcurrencyGate()

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError

    async def list_models(self) -> list[str]:  # pragma: no cover
        return []

    async def complete(self, system: str, user: str, nonce: int = 0) -> LLMResponse:
        """`nonce` distinguishes identical re-runs in the cache; real APIs ignore it."""
        delay = 2.0
        last_err = "unknown error"
        attempt = busy = 0
        while attempt < self.max_attempts:
            wait = self._cooldown_until - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait + random.random() * 0.5)
            ev = None
            if self.limiter:
                ev = await self.limiter.acquire((len(system) + len(user)) // 3, min(self.s.max_tokens, 150))
            await self.gate.acquire()
            ok = False
            t0 = time.monotonic()
            try:
                r = await self._call(system, user, set(self.dropped))
                ok = True
                if ev is not None and (r.in_tokens or r.out_tokens):
                    ev[1], ev[2] = float(r.in_tokens or 0), float(r.out_tokens or 0)   # correct the reservation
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
                if e.concurrency:
                    # Nothing was processed; just too many open at once. Lower the cap and retry soon,
                    # without the shared cool-down that a per-minute limit needs.
                    if ev is not None:
                        ev[1] = ev[2] = 0.0
                    self.gate.shrink()
                    self.notes.add("The API limits how many requests may be in flight at once; this run "
                                   "lowered its parallel requests to fit and raised them again while calls "
                                   "succeeded.")
                    busy += 1
                    if busy > self.max_concurrency_retries:
                        attempt = self.max_attempts
                        break
                    await asyncio.sleep(0.5 + random.random())
                    continue
                attempt += 1
                conn_failures = getattr(self, "_conn_failures", 0) + (1 if e.connection else 0)
                self._conn_failures = conn_failures
                if e.connection and attempt >= 3:
                    # server unreachable (wrong base_url, Ollama not running, offline): fail fast
                    return LLMResponse(None, error=f"cannot reach the API: {last_err}"[:1000])
                if e.rate_limited:
                    self._cooldown_until = max(self._cooldown_until, time.monotonic() + delay)
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 60)
                continue
            except Exception as e:  # noqa: BLE001  non-retryable (auth, bad model id, ...)
                return LLMResponse(None, error=f"{type(e).__name__}: {e}"[:1000])
            finally:
                await self.gate.release(ok)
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
        cause = exc.__cause__
        why = f" [cause: {type(cause).__name__}: {str(cause)[:200]}]" if cause is not None else ""
        return RetryableError((msg[:300] or type(exc).__name__) + why, connection=True)
    # dropped mid-response (httpx ReadError etc.): transient, retry normally
    if any(n in name for n in ("readerror", "writeerror", "protocolerror", "networkerror", "pooltimeout")):
        return RetryableError(msg[:300] or type(exc).__name__)
    if code == 429 and ("insufficient_quota" in low or "limit: 0" in low):
        # out of credit, or a model with zero quota on this plan: retrying never helps
        return QuotaExhausted(msg[:600])
    if "credit balance is too low" in low or "purchase credits" in low:
        # Anthropic sends this as a 400 when prepaid credits run out: stop the run
        return QuotaExhausted("out of API credits: " + msg[:560])
    if code == 429 and ("perday" in low.replace(" ", "") or "requests per day" in low or "tokens per day" in low):
        # daily cap reached (e.g. Gemini free tier RPD): stop now, resume after the reset
        return QuotaExhausted("daily limit reached: " + msg[:560])
    if code == 402 and "in-flight" in low:
        # OpenRouter on a low balance: too many requests in flight for the credit left; fewer in flight
        # settles it, like Anthropic's concurrency 429 (a plain 402 means out of credit and stays fatal)
        return RetryableError(msg[:300], rate_limited=True, concurrency=True)
    if code == 429 and "concurrent requests" in low:
        return RetryableError(msg[:300], rate_limited=True, concurrency=True)
    if code == 429 or code == 529 or "overloaded" in low:
        return RetryableError(msg[:300], rate_limited=True)
    if code in (408, 409, 500, 502, 503, 504) or "timeout" in name:
        return RetryableError(msg[:300])
    if code in (400, 422):
        p = find_rejected_param(msg, present)
        if p:
            return UnsupportedParam(p, msg[:300])
    return exc

"""Provider adapters, tested against a local fake OpenAI-compatible server and by
inspecting the request each adapter builds (no network, no keys)."""
import asyncio
import pytest
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from judgebias.providers import ModelSettings, make_provider
from judgebias.providers.base import RetryableError, UnsupportedParam, classify, find_rejected_param

SEEN: list[dict] = []


class FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(body)
        if "temperature" in body:  # simulate a reasoning model that rejects temperature
            return self._send(400, {"error": {"message": "Unsupported parameter: 'temperature' is not supported "
                                              "with this model.", "type": "invalid_request_error",
                                              "param": "temperature"}})
        content = '{"verdict": "B", "confidence": 81, "reason": "ok"}'
        message = {"role": "assistant", "content": content}
        if body["model"] == "fake-thinker":       # Ollama / OpenRouter style: trace in a separate field
            message["reasoning"] = "First compare A and B. B follows the instruction."
        elif body["model"] == "fake-inline-think":  # servers that inline the trace in the content
            message["content"] = "<think>Inline trace.</think>" + content
        lp = {"content": [{"token": '{"verdict": "', "logprob": 0.0, "bytes": None, "top_logprobs": []},
                          {"token": "B", "logprob": -0.2, "bytes": None,
                           "top_logprobs": [{"token": "B", "logprob": -0.2, "bytes": None},
                                            {"token": "A", "logprob": -1.8, "bytes": None}]}]}
        self._send(200, {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "stop", "logprobs": lp,
                                      "message": message}],
                         "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129}})

    def do_GET(self):
        self._send(200, {"object": "list", "data": [{"id": "m1", "object": "model", "created": 0, "owned_by": "x"}]})

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


def test_openai_compat_roundtrip_drops_rejected_param_and_reads_logprobs():
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        prov = make_provider(ModelSettings("openai_compat", "fake-model", temperature=0.0,
                                           base_url=f"http://127.0.0.1:{srv.server_port}/v1"))
        r = asyncio.run(prov.complete("sys", "user"))
        assert r.error is None and r.text.startswith('{"verdict": "B"')
        assert r.in_tokens == 120 and r.tokens[1]["top"][1]["token"] == "A"
        assert "temperature" in prov.dropped and any("temperature" in n for n in r.notes)
        last = SEEN[-1]
        assert "temperature" not in last and last["logprobs"] is True and "max_tokens" in last
        assert last["response_format"]["type"] == "json_schema"
        assert asyncio.run(prov.list_models()) == ["m1"]
    finally:
        srv.shutdown()


def test_openai_uses_max_completion_tokens():
    prov = make_provider(ModelSettings("openai", "gpt-x", reasoning_effort="low"))
    kw = prov._kwargs("s", "u", set())
    assert "max_completion_tokens" in kw and kw["reasoning_effort"] == "low"
    assert "logprobs" not in prov._kwargs("s", "u", {"logprobs"})


def test_anthropic_request_shape():
    prov = make_provider(ModelSettings("anthropic", "claude-x", temperature=None))
    kw = prov._kwargs("sys", "u", set())
    assert kw["system"] == "sys" and kw["thinking"] == {"type": "disabled"}
    assert kw["output_config"]["format"]["type"] == "json_schema" and "extra_body" not in kw
    kw = make_provider(ModelSettings("anthropic", "claude-x", temperature=0.0, reasoning_effort="high"))._kwargs("s", "u", set())
    assert kw["thinking"] == {"type": "adaptive"} and kw["output_config"]["effort"] == "high"
    assert kw["extra_body"] == {"temperature": 0.0}


def test_gemini_config_shape():
    prov = make_provider(ModelSettings("gemini", "gemini-x", reasoning_effort="low"))
    config, present = prov._config("sys", set())
    assert config.system_instruction == "sys" and config.response_mime_type == "application/json"
    assert config.response_logprobs is True and config.thinking_config.thinking_level.value == "LOW"
    config, _ = prov._config("sys", {"response_logprobs", "temperature"})
    assert config.response_logprobs is None and config.temperature is None


class _E(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.status_code = code


def test_error_classification():
    assert isinstance(classify(_E(429, "rate limited"), set()), RetryableError)
    assert isinstance(classify(_E(529, "Overloaded"), set()), RetryableError)
    e = classify(_E(400, "`temperature` is deprecated for this model"), {"temperature", "model"})
    assert isinstance(e, UnsupportedParam) and e.param == "temperature"
    assert find_rejected_param("logprobs are not supported", {"logprobs", "top_logprobs"}) == "logprobs"
    assert find_rejected_param("top_logprobs must be <= 5", {"logprobs", "top_logprobs"}) == "top_logprobs"
    auth = _E(401, "invalid api key")
    assert classify(auth, {"temperature"}) is auth


def test_unreachable_server_fails_fast():
    import time as _t
    prov = make_provider(ModelSettings("openai_compat", "m", base_url="http://127.0.0.1:9/v1"))
    t0 = _t.monotonic()
    r = asyncio.run(prov.complete("s", "u"))
    assert r.error and "cannot reach" in r.error and _t.monotonic() - t0 < 20


def test_quota_and_network_classification():
    from judgebias.providers.base import QuotaExhausted

    class ReadError(Exception):
        pass
    assert isinstance(classify(ReadError(""), set()), RetryableError)
    assert isinstance(classify(_E(429, "You exceeded your current quota. insufficient_quota"), set()), QuotaExhausted)
    assert isinstance(classify(_E(429, "Quota exceeded for metric x, limit: 0, model: y"), set()), QuotaExhausted)
    r = classify(_E(429, "RESOURCE_EXHAUSTED per minute"), set())
    assert isinstance(r, RetryableError) and r.rate_limited


def test_gemini_drops_logprobs_under_either_name():
    prov = make_provider(ModelSettings("gemini", "gemini-x", logprobs=True))
    e = classify(_E(400, "Logprobs is not enabled for this model"), prov._config("s", set())[1])
    assert isinstance(e, UnsupportedParam)
    config, _ = prov._config("s", {e.param})
    assert config.response_logprobs is None and config.logprobs is None


def test_rate_limiter_caps_requests_per_minute(monkeypatch):
    from judgebias.providers import base
    clock = {"t": 1000.0}
    monkeypatch.setattr(base.time, "monotonic", lambda: clock["t"])

    async def fake_sleep(dt):
        clock["t"] += dt
    monkeypatch.setattr(base.asyncio, "sleep", fake_sleep)
    lim = base.RateLimiter(rpm=3, tpm=1000)

    async def go():
        times = []
        for _ in range(7):
            await lim.acquire(100)
            times.append(clock["t"])
        return times
    t = asyncio.run(go())
    assert t[2] - t[0] < 1 and t[3] - t[0] >= 60 and t[6] - t[0] >= 120   # 3 per minute


def test_rate_limiter_caps_tokens_per_minute(monkeypatch):
    from judgebias.providers import base
    clock = {"t": 0.0}
    monkeypatch.setattr(base.time, "monotonic", lambda: clock["t"])

    async def fake_sleep(dt):
        clock["t"] += dt
    monkeypatch.setattr(base.asyncio, "sleep", fake_sleep)
    lim = base.RateLimiter(rpm=None, tpm=1000)

    async def go():
        out = []
        for _ in range(4):
            await lim.acquire(400)
            out.append(clock["t"])
        return out
    t = asyncio.run(go())
    assert t[1] - t[0] < 1 and t[2] - t[0] >= 60   # 2 x 400 fit in 1000, the third waits


def test_rate_limiter_caps_output_tokens_separately(monkeypatch):
    """Anthropic: 2M input but only 400K output tokens a minute. Output must bind on its own."""
    from judgebias.providers import base
    clock = {"t": 0.0}
    monkeypatch.setattr(base.time, "monotonic", lambda: clock["t"])

    async def fake_sleep(dt):
        clock["t"] += dt
    monkeypatch.setattr(base.asyncio, "sleep", fake_sleep)
    lim = base.RateLimiter(rpm=None, tpm=10_000, otpm=300)

    async def go():
        out = []
        for _ in range(4):
            await lim.acquire(100, 150)
            out.append(clock["t"])
        return out
    t = asyncio.run(go())
    assert t[1] - t[0] < 1 and t[2] - t[0] >= 60   # input has room for all four; output fits two


def test_gemini_folds_system_prompt_when_rejected():
    from judgebias.providers.base import find_rejected_param
    prov = make_provider(ModelSettings("gemini", "gemma-x"))
    _, present = prov._config("sys", set())
    assert find_rejected_param("Developer instruction is not enabled for models/gemma-x", present) == "system_instruction"
    config, _ = prov._config("sys", {"system_instruction"})
    assert config.system_instruction is None


def test_anthropic_out_of_credits_stops_the_run():
    from judgebias.providers.base import QuotaExhausted
    e = classify(_E(400, "Your credit balance is too low to access the Anthropic API. Please go to "
                         "Plans & Billing to upgrade or purchase credits."),
                 {"model", "max_tokens", "system", "messages", "thinking", "output_config"})
    assert isinstance(e, QuotaExhausted) and "credits" in str(e)


def test_daily_quota_stops_cleanly():
    from judgebias.providers.base import QuotaExhausted
    e = classify(_E(429, "Quota exceeded for metric: generate_content_free_tier_requests, "
                         "GenerateRequestsPerDayPerProjectPerModel-FreeTier"), set())
    assert isinstance(e, QuotaExhausted) and str(e).startswith("daily limit")



def _serve():
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_thinking_on_raises_the_output_budget_and_returns_the_reasoning_trace():
    srv = _serve()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/v1"
        prov = make_provider(ModelSettings("openai_compat", "fake-thinker", temperature=None, base_url=url,
                                           max_tokens=256, thinking=True))
        r = asyncio.run(prov.complete("sys", "user"))
        assert r.error is None and r.text.startswith('{"verdict": "B"')
        assert r.reasoning == "First compare A and B. B follows the instruction."
        assert SEEN[-1]["max_tokens"] == 8192 and "reasoning_effort" not in SEEN[-1]   # server default thinks
        prov = make_provider(ModelSettings("openai_compat", "fake-inline-think", temperature=None, base_url=url))
        r = asyncio.run(prov.complete("sys", "user"))
        assert r.reasoning == "Inline trace." and r.text.startswith('{"verdict": "B"')
        # a model that keeps reasoning with thinking off is flagged in the run notes
        prov = make_provider(ModelSettings("openai_compat", "fake-thinker", temperature=None, base_url=url, thinking=False))
        r = asyncio.run(prov.complete("sys", "user"))
        assert any("reasons even with thinking off" in n for n in r.notes)
    finally:
        srv.shutdown()


def test_thinking_off_and_unset_requests():
    url = "http://127.0.0.1:1/v1"
    off = make_provider(ModelSettings("openai_compat", "m", thinking=False, max_tokens=256, base_url=url))._kwargs("s", "u", set())
    assert off["reasoning_effort"] == "none" and off["max_tokens"] == 256
    unset = make_provider(ModelSettings("openai_compat", "m", max_tokens=256, base_url=url))._kwargs("s", "u", set())
    assert "reasoning_effort" not in unset and unset["max_tokens"] == 256
    on = make_provider(ModelSettings("openai_compat", "m", thinking=True, reasoning_effort="low",
                                     thinking_max_tokens=4000, base_url=url))._kwargs("s", "u", set())
    assert on["reasoning_effort"] == "low" and on["max_tokens"] == 4000


def test_thinking_leaves_existing_cache_keys_alone():
    base = ModelSettings("openai_compat", "m")
    assert "thinking" not in base.cache_signature()
    assert ModelSettings("openai_compat", "m", thinking=False).cache_signature()["thinking"] is False
    on = ModelSettings("openai_compat", "m", thinking=True).cache_signature()
    assert on["thinking"] is True and on["thinking_max_tokens"] == 8192


def test_anthropic_and_gemini_thinking_toggle():
    kw = make_provider(ModelSettings("anthropic", "claude-x", temperature=None, thinking=True))._kwargs("s", "u", set())
    assert kw["thinking"] == {"type": "adaptive"} and kw["max_tokens"] == 8192 and "effort" not in kw["output_config"]
    kw = make_provider(ModelSettings("anthropic", "claude-x", temperature=None, thinking=False,
                                     reasoning_effort="high"))._kwargs("s", "u", set())
    assert kw["thinking"] == {"type": "disabled"}
    config, _ = make_provider(ModelSettings("gemini", "gemini-x", thinking=True))._config("sys", set())
    assert config.thinking_config.include_thoughts is True and config.max_output_tokens == 8192
    config, _ = make_provider(ModelSettings("gemini", "gemini-x", thinking=False))._config("sys", set())
    assert config.thinking_config.thinking_level.value == "MINIMAL"


def test_concurrency_limit_is_learned_and_every_call_succeeds(monkeypatch):
    """Anthropic's 'Number of concurrent requests ... exceeded' 429: the provider must settle under
    the hidden cap and finish every call, instead of backing off for a minute and giving up."""
    from judgebias.providers import base
    real_sleep = asyncio.sleep
    monkeypatch.setattr(base.asyncio, "sleep", lambda dt: real_sleep(0))
    CAP = 4

    class Busy(base.Provider):
        inflight = peak = rejected = 0

        async def _call(self, system, user, dropped):
            Busy.inflight += 1
            try:
                if Busy.inflight > CAP:
                    Busy.rejected += 1
                    raise base.classify(Exception("Error code: 429 - Number of concurrent requests across all "
                                                  "models has exceeded your organization's limit."), set())
                Busy.peak = max(Busy.peak, Busy.inflight)
                await real_sleep(0.002)
                return base.LLMResponse('{"verdict": "A", "confidence": 50, "reason": "x"}', 10, 5)
            finally:
                Busy.inflight -= 1

    p = Busy(ModelSettings("mock", "m"))

    async def go():
        return await asyncio.gather(*[p.complete("s", f"u{i}") for i in range(300)])
    out = asyncio.run(go())
    assert all(r.error is None for r in out) and Busy.peak <= CAP
    assert p.gate.limit is not None and p.gate.limit <= CAP + 1
    assert Busy.rejected < 150                     # it stops hammering once it has learned the cap
    assert any("in flight at once" in n for n in p.notes) and len(p.notes) == 1


def test_concurrency_429_is_told_apart_from_per_minute_limits():
    from judgebias.providers import base
    e = base.classify(Exception("Error code: 429 - Number of concurrent requests across all models has exceeded"), set())
    assert isinstance(e, base.RetryableError) and e.concurrency
    e = base.classify(Exception("Error code: 429 - rate_limit_error: output tokens per minute"), set())
    assert isinstance(e, base.RetryableError) and e.rate_limited and not e.concurrency


def test_anthropic_switches_thinking_off_to_between_tools_when_asked():
    """Claude Sonnet 5.5: 'To turn thinking off on this model, send "thinking": {"type": "between_tools"}
    instead of {"type": "disabled"}.' The provider must follow that once and keep thinking off."""
    pytest.importorskip("anthropic")
    from judgebias.providers.anthropic_p import AnthropicProvider
    p = AnthropicProvider(ModelSettings("anthropic", "claude-sonnet-5-5", temperature=None, structured=True))
    sent = []

    class Msg:
        def __init__(self):
            self.content = [type("B", (), {"type": "text", "text": '{"verdict": "A", "confidence": 70, "reason": "x"}'})()]
            self.model = "claude-sonnet-5-5"
            self.stop_reason = "end_turn"
            self.usage = type("U", (), {"input_tokens": 10, "output_tokens": 5})()

    class Messages:
        async def create(self, **kw):
            sent.append(kw.get("thinking"))
            if kw.get("thinking", {}).get("type") == "disabled":
                raise Exception('Error code: 400 - To turn thinking off on this model, send "thinking": '
                                '{"type": "between_tools"} instead of {"type": "disabled"}.')
            return Msg()

    p.client = type("C", (), {"messages": Messages()})()
    r1 = asyncio.run(p.complete("s", "u1"))
    r2 = asyncio.run(p.complete("s", "u2"))
    assert r1.error is None and r2.error is None and r1.text.startswith("{")
    assert sent == [{"type": "disabled"}, {"type": "between_tools"}, {"type": "between_tools"}]


def test_anthropic_uses_low_effort_when_thinking_cannot_be_turned_off():
    """Opus 5.5: '"thinking.type.disabled" is not supported for this model. Use "thinking.type.adaptive" and
    "output_config.effort"'. The provider must switch to adaptive thinking at the lowest effort."""
    pytest.importorskip("anthropic")
    from judgebias.providers.anthropic_p import AnthropicProvider
    p = AnthropicProvider(ModelSettings("anthropic", "claude-opus-5-5", temperature=None, structured=True,
                                        max_tokens=2048))
    sent = []

    class Msg:
        def __init__(self):
            self.content = [type("B", (), {"type": "text", "text": '{"verdict": "B", "confidence": 80, "reason": "x"}'})()]
            self.model, self.stop_reason = "claude-opus-5-5", "end_turn"
            self.usage = type("U", (), {"input_tokens": 10, "output_tokens": 50})()

    class Messages:
        async def create(self, **kw):
            sent.append((kw.get("thinking"), (kw.get("output_config") or {}).get("effort")))
            if kw.get("thinking", {}).get("type") == "disabled":
                raise Exception('Error code: 400 - "thinking.type.disabled" is not supported for this model. Use '
                                '"thinking.type.adaptive" and "output_config.effort" to control thinking behavior.')
            return Msg()

    p.client = type("C", (), {"messages": Messages()})()
    assert asyncio.run(p.complete("s", "u1")).error is None
    assert asyncio.run(p.complete("s", "u2")).error is None
    assert sent == [({"type": "disabled"}, None), ({"type": "adaptive"}, "low"), ({"type": "adaptive"}, "low")]


def test_openrouter_in_flight_402_is_a_concurrency_retry():
    from judgebias.providers import base
    e = base.classify(Exception("Error code: 402 - This request would exceed your available credits given your "
                                "current in-flight requests. Retry after in-flight requests settle, or add credits."), set())
    assert isinstance(e, base.RetryableError) and e.concurrency
    plain = base.classify(Exception("Error code: 402 - Insufficient credits"), set())
    assert not isinstance(plain, base.RetryableError)

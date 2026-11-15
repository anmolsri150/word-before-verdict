"""OpenAI Chat Completions, also used for any OpenAI-compatible server
(Ollama, vLLM, llama.cpp, Together, OpenRouter, ...) via base_url."""
from __future__ import annotations

import os

from ..parsing import JUDGE_SCHEMA
from .base import LLMResponse, ModelSettings, Provider, classify


class OpenAIProvider(Provider):
    compat = False

    def __init__(self, settings: ModelSettings):
        super().__init__(settings)
        import openai

        key_env = settings.api_key_env or ("OPENAI_COMPAT_API_KEY" if self.compat else "OPENAI_API_KEY")
        # A placeholder lets the client construct; the first call then fails with a clear auth error.
        key = os.environ.get(key_env) or ("not-needed" if self.compat else f"missing-{key_env}")
        timeout = 600.0 if self.compat else 180.0
        self.client = openai.AsyncOpenAI(api_key=key, base_url=settings.base_url or None, timeout=timeout)

    def _kwargs(self, system: str, user: str, dropped: set[str]) -> dict:
        s = self.s
        kw: dict = {"model": s.model, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}]}
        tok_param = "max_tokens" if self.compat else "max_completion_tokens"
        if tok_param in dropped:
            tok_param = "max_tokens"
        kw[tok_param] = s.max_tokens
        if s.temperature is not None and "temperature" not in dropped:
            kw["temperature"] = s.temperature
        if s.logprobs and "logprobs" not in dropped:
            kw["logprobs"] = True
            if "top_logprobs" not in dropped:
                kw["top_logprobs"] = 5
        if s.reasoning_effort and "reasoning_effort" not in dropped:
            kw["reasoning_effort"] = s.reasoning_effort
        if s.structured and "response_format" not in dropped:
            kw["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "verdict", "schema": JUDGE_SCHEMA, "strict": True}}
        if s.extra_body:
            kw["extra_body"] = s.extra_body
        return kw

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:
        kw = self._kwargs(system, user, dropped)
        try:
            r = await self.client.chat.completions.create(**kw)
        except Exception as e:  # noqa: BLE001
            raise classify(e, set(kw) - {"extra_body"}) from e
        ch = r.choices[0]
        tokens = None
        if ch.logprobs is not None and getattr(ch.logprobs, "content", None):
            tokens = [{"token": t.token, "logprob": t.logprob,
                       "top": [{"token": a.token, "logprob": a.logprob} for a in (t.top_logprobs or [])]}
                      for t in ch.logprobs.content]
        u = r.usage
        return LLMResponse(
            text=ch.message.content, tokens=tokens, model=r.model, truncated=ch.finish_reason == "length",
            in_tokens=getattr(u, "prompt_tokens", 0) or 0, out_tokens=getattr(u, "completion_tokens", 0) or 0,
        )

    async def list_models(self) -> list[str]:
        out = []
        async for m in self.client.models.list():
            out.append(m.id)
        return sorted(out)


class OpenAICompatProvider(OpenAIProvider):
    compat = True

"""Anthropic Messages API.

Note: current Claude models do not accept a `temperature` parameter (the installed
SDK no longer exposes it). If a temperature is configured we try it once via
extra_body; when rejected, runs use the model's default sampling and the run
records that note. Keep this in mind when comparing noise floors across vendors.
Claude's API does not return token logprobs, so logprob confidence is empty.
"""
from __future__ import annotations

import os

from ..parsing import JUDGE_SCHEMA
from .base import LLMResponse, ModelSettings, Provider, classify


def s_model(p) -> str:
    return p.s.model


class AnthropicProvider(Provider):
    def __init__(self, settings: ModelSettings):
        super().__init__(settings)
        import anthropic

        key = os.environ.get(settings.api_key_env or "ANTHROPIC_API_KEY")
        self.client = anthropic.AsyncAnthropic(api_key=key, timeout=180)
        # How to say "no thinking". Newer models (Claude Sonnet 5.5) reject {"type": "disabled"} and ask
        # for {"type": "between_tools"}: no thinking before the reply, only between tool calls, and we
        # use no tools. Switched once, on the API's own instruction, then kept for the run.
        self.thinking_off: dict = {"type": "disabled"}

    def _kwargs(self, system: str, user: str, dropped: set[str]) -> dict:
        s = self.s
        kw: dict = {"model": s.model, "max_tokens": s.effective_max_tokens(), "system": system,
                    "messages": [{"role": "user", "content": user}]}
        output_config: dict = {}
        thinking_on = s.thinking if s.thinking is not None else bool(s.reasoning_effort)
        if thinking_on:
            if "thinking" not in dropped:
                kw["thinking"] = {"type": "adaptive"}
            if s.reasoning_effort:
                output_config["effort"] = s.reasoning_effort
        elif "thinking" not in dropped:
            kw["thinking"] = dict(self.thinking_off)
            if self.thinking_off["type"] == "adaptive":
                output_config["effort"] = "low"     # thinking can't be turned off; keep it to a minimum
        if s.structured:
            output_config["format"] = {"type": "json_schema", "schema": JUDGE_SCHEMA}
        if output_config and "output_config" not in dropped:
            kw["output_config"] = output_config
        if s.temperature is not None and "temperature" not in dropped:
            kw["extra_body"] = {"temperature": s.temperature}
        return kw

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:
        kw = self._kwargs(system, user, dropped)
        present = set(kw) | ({"temperature"} if "extra_body" in kw else set())
        try:
            r = await self.client.messages.create(**kw)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            if kw.get("thinking", {}).get("type") == "disabled" and "between_tools" in msg:
                self.thinking_off = {"type": "between_tools"}
                self.notes.add(f"{s_model(self)} does not accept thinking 'disabled'; sent 'between_tools' "
                               "instead (no thinking before the reply).")
                return await self._call(system, user, dropped)
            if (kw.get("thinking", {}).get("type") == "disabled" and "thinking.type.adaptive" in msg
                    and "not supported" in msg):
                # Opus 5.5: thinking is always on; the lowest effort is the closest to "off"
                self.thinking_off = {"type": "adaptive"}
                self.notes.add(f"{s_model(self)} cannot turn thinking off; sent adaptive thinking at effort 'low'. "
                               "Its replies include some thinking, billed as output and counted against max tokens.")
                return await self._call(system, user, dropped)
            raise classify(e, present) from e
        text = "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        reasoning = "".join(getattr(b, "thinking", "") or "" for b in r.content if getattr(b, "type", "") == "thinking")
        return LLMResponse(text=text, model=r.model, truncated=r.stop_reason == "max_tokens",
                           in_tokens=r.usage.input_tokens or 0, out_tokens=r.usage.output_tokens or 0,
                           reasoning=reasoning or None)

    async def list_models(self) -> list[str]:
        out = []
        async for m in self.client.models.list():
            out.append(m.id)
        return out

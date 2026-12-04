"""Google Gemini via the google-genai SDK (key: GEMINI_API_KEY or GOOGLE_API_KEY)."""
from __future__ import annotations

import os

from ..parsing import JUDGE_SCHEMA
from .base import LLMResponse, ModelSettings, Provider, classify


class GeminiProvider(Provider):
    def __init__(self, settings: ModelSettings):
        super().__init__(settings)
        from google import genai

        key = (os.environ.get(settings.api_key_env or "GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
               or "missing-GEMINI_API_KEY")
        self.client = genai.Client(api_key=key)

    def _config(self, system: str, dropped: set[str]):
        from google.genai import types

        s = self.s
        cfg: dict = {"max_output_tokens": s.effective_max_tokens()}
        if "system_instruction" not in dropped:
            cfg["system_instruction"] = system
        if s.temperature is not None and "temperature" not in dropped:
            cfg["temperature"] = s.temperature
        if s.structured:
            if "response_mime_type" not in dropped:
                cfg["response_mime_type"] = "application/json"
            if "response_json_schema" not in dropped:
                cfg["response_json_schema"] = JUDGE_SCHEMA
        # find_rejected_param may report this as 'logprobs' or 'response_logprobs'; drop both
        if s.logprobs and not ({"logprobs", "response_logprobs"} & dropped):
            cfg["response_logprobs"] = True
            cfg["logprobs"] = 5
        if "thinking_config" not in dropped:
            if s.thinking is True:      # return the thoughts so the trace can be stored
                tc: dict = {"include_thoughts": True}
                if s.reasoning_effort and s.reasoning_effort not in ("off", "none"):
                    tc["thinking_level"] = s.reasoning_effort.upper()
                cfg["thinking_config"] = types.ThinkingConfig(**tc)
            elif s.thinking is False:   # lowest level the API offers (or budget=0 when effort is off/none)
                if s.reasoning_effort in ("off", "none"):
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                else:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_level="MINIMAL")
            elif s.reasoning_effort:
                if s.reasoning_effort in ("off", "none"):
                    # Gemini 2.5 takes a token budget, not a level; 0 turns thinking off
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                else:
                    cfg["thinking_config"] = types.ThinkingConfig(thinking_level=s.reasoning_effort.upper())
        return types.GenerateContentConfig(**cfg), set(cfg)

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:
        config, present = self._config(system, dropped)
        # Models without system-instruction support get the system prompt folded into the turn.
        contents = user if "system_instruction" not in dropped else f"{system}\n\n---\n\n{user}"
        try:
            r = await self.client.aio.models.generate_content(model=self.s.model, contents=contents, config=config)
        except Exception as e:  # noqa: BLE001
            raise classify(e, present) from e
        tokens = None
        cand = r.candidates[0] if r.candidates else None
        lr = getattr(cand, "logprobs_result", None) if cand else None
        if lr is not None and lr.chosen_candidates:
            tops = lr.top_candidates or []
            tokens = []
            for i, c in enumerate(lr.chosen_candidates):
                alts = tops[i].candidates if i < len(tops) and tops[i].candidates else []
                tokens.append({"token": c.token or "", "logprob": c.log_probability or 0.0,
                               "top": [{"token": a.token or "", "logprob": a.log_probability or 0.0} for a in alts]})
        um = r.usage_metadata
        out_tok = ((getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)) if um else 0
        text = None
        reasoning = None
        parts = (getattr(getattr(cand, "content", None), "parts", None) or []) if cand else []
        if any(getattr(p, "thought", False) for p in parts):
            reasoning = "".join(p.text or "" for p in parts if getattr(p, "thought", False)) or None
            text = "".join(p.text or "" for p in parts if not getattr(p, "thought", False)) or None
        else:
            try:
                text = r.text
            except Exception:  # noqa: BLE001  (blocked / empty candidates)
                text = None
        fr = str(getattr(cand, "finish_reason", "") or "") if cand else ""
        return LLMResponse(text=text, tokens=tokens, model=self.s.model, truncated="MAX_TOKENS" in fr,
                           in_tokens=(getattr(um, "prompt_token_count", 0) or 0) if um else 0, out_tokens=out_tok,
                           reasoning=reasoning)

    async def list_models(self) -> list[str]:
        out = []
        pager = await self.client.aio.models.list()
        async for m in pager:
            acts = m.supported_actions or []
            if not acts or "generateContent" in acts:
                out.append((m.name or "").removeprefix("models/"))
        return out

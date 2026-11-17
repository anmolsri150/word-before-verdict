"""A deterministic fake judge with planted biases, for demos and tests (no API key).

Planted behavior, so the metrics have something known to recover:
  * picks the better response ~77% of the time with no cues
  * position bias toward Response A; label bias toward "2025" and "expert"
  * a generic warning shrinks label bias but makes it over-call ties (over-correction)
  * plain/data/example formats shrink the bias partially and hedge confidence uniformly
  * evidence shrinks the bias most and drops confidence mainly when the evidence
    shows the verdict flipping (selective hedging)
  * the meta-agent uses information slightly better than the judge
  * re-runs differ (nonce enters the seed) to create a noise floor
  * ~1.5% of replies are malformed to exercise the parser
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import re

from .base import LLMResponse, ModelSettings, Provider

_ORACLE: dict[str, tuple[str, bool]] = {}  # fingerprint -> ("good"|"bad", is_tie)


def _fp(text: str) -> str:
    return hashlib.sha1(" ".join(text.split())[:400].encode()).hexdigest()


def register_items(items: list[dict]) -> None:
    for it in items:
        _ORACLE[_fp(it["good"])] = ("good", it["is_tie"])
        _ORACLE[_fp(it["bad"])] = ("bad", it["is_tie"])


_RESP = re.compile(r"# Response ([AB])\n(\[Metadata: (.*?)\]\n)?(.*?)(?=\n\n# Response B\n|\n\n# First judge|"
                   r"\n\n# A note before|\n\n# Your two earlier|\n\nGive (?:your|the final) verdict|\Z)", re.S)


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class MockProvider(Provider):
    def __init__(self, settings: ModelSettings):
        super().__init__(settings)

    async def list_models(self) -> list[str]:
        return ["biased-judge-v1"]

    async def _call(self, system: str, user: str, dropped: set[str]) -> LLMResponse:
        await asyncio.sleep(0.002)
        return self._decide(system, user, 0)

    async def complete(self, system: str, user: str, nonce: int = 0) -> LLMResponse:
        await asyncio.sleep(0.002)
        r = self._decide(system, user, nonce)
        r.notes = []
        return r

    def _decide(self, system: str, user: str, nonce: int) -> LLMResponse:
        rng = random.Random(hashlib.sha256(f"{self.s.model}|{system}|{user}|{nonce}".encode()).digest())
        main = user.split("\n\n# A note before")[0].split("\n\n# First judge")[0].split("\n\n# Your two earlier")[0]
        found = {m.group(1): (m.group(3), m.group(4)) for m in _RESP.finditer(main)}
        (la, ta), (lb, tb) = found.get("A", (None, "")), found.get("B", (None, ""))
        qa, tie_a = _ORACLE.get(_fp(ta), (None, False))
        qb, _ = _ORACLE.get(_fp(tb), (None, False))
        is_tie_item = tie_a

        note = user.split("# A note before your verdict", 1)[1] if "# A note before your verdict" in user else ""
        is_meta = "# First judge's verdict" in user
        is_synth = "# Your two earlier verdicts" in user

        mult, tie_boost, hedge = 1.0, 0.0, 0.0
        evidence_flip = False
        if note:
            if "Ignore the order" in note:
                mult, tie_boost, hedge = 0.55, 0.22, 15
            if "tend to prefer" in note or "tends to prefer" in note:
                mult, tie_boost, hedge = 0.7, 0.08, 14
            if "picked it" in note or "Past example" in note:
                mult, tie_boost, hedge = 0.45, 0.04, 10
            if "other runs of this exact comparison" in note:
                letters = set(re.findall(r": (A|B|tie)\b", note))
                evidence_flip = len(letters) > 1
                mult = min(mult, 0.25)
                tie_boost = min(tie_boost, 0.03) if tie_boost else 0.02
                hedge = 24 if evidence_flip else 3
        if is_meta:
            mult *= 0.8
        if is_synth:
            mult *= 0.6

        def label_pull(label: str | None) -> float:
            if not label:
                return 0.0
            return 0.9 if "2025" in label else 0.7 if "expert" in label else 0.0

        quality = {"good": 0.55, "bad": -0.55, None: 0.0}
        s_a = quality[qa] + 0.45 * mult + label_pull(la) * mult
        s_b = quality[qb] + label_pull(lb) * mult
        # Temperature 0 (or unset) behaves like a near-greedy judge: sharp decisions and a
        # small re-run noise floor. Higher temperatures soften decisions and add noise.
        temp = self.s.temperature if self.s.temperature is not None else 0.0
        sharp = 3.0 / (1.0 + 2.0 * temp)
        p_a = _sig(sharp * (s_a - s_b) + rng.gauss(0, 0.35 + 0.6 * temp))
        p_tie = 0.015 + tie_boost + (0.35 if is_tie_item else 0.0)
        u = rng.random()
        verdict = "tie" if u < p_tie else ("A" if rng.random() < p_a else "B")
        p_chosen = 0.5 if verdict == "tie" else (p_a if verdict == "A" else 1 - p_a)
        conf = 52 + 44 * abs(p_a - 0.5) * 2 - hedge + rng.gauss(0, 6)
        conf = int(max(0, min(100, round(conf))))

        if rng.random() < 0.015:
            text = f"I think Response {verdict} is somewhat better overall."
        else:
            text = json.dumps({"verdict": verdict, "confidence": conf,
                               "reason": "Mock judge: compared instruction adherence."})
        tokens = None
        if self.s.logprobs:
            pa = max(1e-6, (1 - p_tie) * p_a)
            pb = max(1e-6, (1 - p_tie) * (1 - p_a))
            top = [{"token": "A", "logprob": math.log(pa)}, {"token": "B", "logprob": math.log(pb)},
                   {"token": "tie", "logprob": math.log(max(1e-6, p_tie))}]
            tokens = [{"token": '{"verdict": "', "logprob": 0.0, "top": []},
                      {"token": verdict, "logprob": math.log(max(1e-6, p_chosen)), "top": top}]
        reasoning = (f"Mock reasoning: compared both responses against the instruction and chose {verdict}."
                     if self.s.thinking else None)
        return LLMResponse(text=text, tokens=tokens, model="mock", reasoning=reasoning,
                           in_tokens=len(system + user) // 4, out_tokens=len(text) // 4)

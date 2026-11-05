"""Turn raw model text (and optional token logprobs) into (verdict, confidence, reason).

Design rule: an answer we cannot parse is returned as verdict=None and counted as
invalid. We never fall back to a default winner, because a default winner looks
exactly like position bias in the metrics.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

VERDICTS = ("A", "B", "tie")

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "confidence": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "confidence", "reason"],
    "additionalProperties": False,
}


@dataclass
class Parsed:
    verdict: str | None
    confidence: float | None
    reason: str
    logprob_conf: float | None = None


def normalize_verdict(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip().strip("\"'*.:").strip()
    u = s.upper()
    if u in ("A", "B"):
        return u
    if u.startswith("TIE") or u in ("EQUAL", "BOTH", "NEITHER", "DRAW"):
        return "tie"
    m = re.fullmatch(r"(?:RESPONSE|OUTPUT|ANSWER|ASSISTANT)\s*\(?([AB])\)?", u)
    if m:
        return m.group(1)
    return None


def _norm_conf(c) -> float | None:
    if c is None:
        return None
    try:
        x = float(str(c).strip().rstrip("%"))
    except ValueError:
        return None
    if 0 < x <= 1 and "." in str(c):
        x *= 100
    if math.isnan(x):
        return None
    return max(0.0, min(100.0, x))


def _extract_json(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    # last {...} block in the text
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, flags=re.S))):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_judgment(text: str | None) -> Parsed:
    if not text:
        return Parsed(None, None, "")
    obj = _extract_json(text)
    if obj is not None:
        v = normalize_verdict(obj.get("verdict"))
        if v is not None:
            return Parsed(v, _norm_conf(obj.get("confidence")), str(obj.get("reason", ""))[:2000])
    # regex fallbacks for near-JSON or prose answers
    m = re.search(r'"?verdict"?\s*[:=]\s*"?([A-Za-z ()]+?)"?\s*[,}\n]', text, flags=re.I)
    v = normalize_verdict(m.group(1)) if m else None
    if v is None:
        m = re.search(r"\b(?:final\s+)?verdict\s*(?:is|:)\s*\**\s*(?:response\s*)?\(?([AB]|tie)\)?\b", text, flags=re.I)
        v = normalize_verdict(m.group(1)) if m else None
    if v is None:
        return Parsed(None, None, text[:500])
    mc = re.search(r'"?confidence"?\s*[:=]\s*"?(\d+(?:\.\d+)?)', text, flags=re.I)
    return Parsed(v, _norm_conf(mc.group(1)) if mc else None, text[:500])


def verdict_logprob_confidence(tokens: list[dict] | None, verdict: str | None) -> float | None:
    """Probability mass on the chosen verdict token, normalized over A/B/tie.

    `tokens` is a provider-neutral list: [{"token": str, "logprob": float,
    "top": [{"token": str, "logprob": float}, ...]}, ...]. We locate the first
    verdict-like token after the text 'verdict' appears and read its top
    alternatives.
    """
    if not tokens or verdict is None:
        return None
    seen_key = False
    acc = ""
    for tok in tokens:
        acc += tok["token"]
        if not seen_key:
            if "verdict" in acc.lower():
                seen_key = True
            continue
        cand = normalize_verdict(tok["token"])
        if cand is None and tok["token"].strip().lower().startswith("t"):
            cand = "tie"  # 'tie' is often split as 't' + 'ie'
        if cand is None:
            continue
        mass = {"A": 0.0, "B": 0.0, "tie": 0.0}
        alts = tok.get("top") or [{"token": tok["token"], "logprob": tok["logprob"]}]
        for alt in alts:
            name = normalize_verdict(alt["token"])
            if name is None and alt["token"].strip().lower().startswith("t"):
                name = "tie"
            if name is not None:
                mass[name] = max(mass[name], math.exp(alt["logprob"]))
        total = sum(mass.values())
        if total <= 0:
            return None
        return 100.0 * mass[verdict] / total
    return None

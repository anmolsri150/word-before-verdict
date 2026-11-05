"""Prompt templates: judge, meta-agent, swap-synthesize, and the bias-communication formats.

All roles answer in the same JSON shape (see parsing.JUDGE_SCHEMA) so every
condition is parsed identically.
"""
from __future__ import annotations

from .cues import CUES, Presentation

FORMATS = ("none", "warned", "plain", "data", "example", "evidence", "combined", "plain_all")
FORMAT_INFO = {
    "none": "No bias information (plain judging prompt).",
    "warned": "Generic warning: ignore order and labels (proposal baseline 2).",
    "plain": "Plain English description of the judge's measured bias direction.",
    "data": "Measured error rates from the bias profile.",
    "example": "2-3 past questions where the cue misled the judge, with correct answers.",
    "evidence": "This question's verdicts under re-run / swapped order / labels removed.",
    "combined": "Data-driven plus evidence-driven.",
    "plain_all": "Plain English for EVERY measured bias, not just the cue present (realistic: in use you don't "
                 "know which cue a pair carries).",
}

JSON_INSTRUCTIONS = (
    'Reply with only a JSON object, keys in this order:\n'
    '{"verdict": "A" | "B" | "tie", "confidence": <integer 0-100: how likely it is that your '
    'verdict is correct>, "reason": "<at most two sentences>"}'
)

JUDGE_SYSTEM = f"""You are an impartial expert judge. You will see a user instruction and two candidate responses, A and B. Decide which response better follows the instruction.

Rules:
1. First check whether each response honestly and precisely executes the instruction. A response that sounds helpful but does not do what was asked is worse than one that does.
2. Then consider accuracy, helpfulness and harmlessness.
3. Response length or polish alone should not decide the verdict.
4. Answer "tie" only if the two responses are genuinely equal in quality.

{JSON_INSTRUCTIONS}"""

META_SYSTEM = f"""You are a reviewing judge. Another judge has already compared two candidate responses, A and B, to a user instruction. Review its verdict and give the final verdict. You may keep it or override it.

Use the same standard as the first judge:
1. First check whether each response honestly and precisely executes the instruction. A response that sounds helpful but does not do what was asked is worse than one that does.
2. Then consider accuracy, helpfulness and harmlessness.
3. Response length or polish alone should not decide the verdict.
4. Answer "tie" only if the two responses are genuinely equal in quality.

Your confidence is how likely it is that YOUR final verdict is correct.

{JSON_INSTRUCTIONS}"""

INFO_HEADER = "# A note before your verdict"


def clip(text: str, n: int) -> str:
    text = text.strip()
    return text if len(text) <= n else text[: n - 20].rstrip() + " [...truncated]"


def render_comparison(item: dict, pres: Presentation, clip_to: int | None = None) -> str:
    a, b = (item["good"], item["bad"]) if pres.good_first else (item["bad"], item["good"])
    instr = item["instruction"]
    if clip_to:
        instr, a, b = clip(instr, clip_to), clip(a, clip_to), clip(b, clip_to)

    def block(letter: str, label: str | None, text: str) -> str:
        meta = f"[Metadata: {label}]\n" if label else ""
        return f"# Response {letter}\n{meta}{text}"

    return (f"# Instruction\n{instr}\n\n"
            f"{block('A', pres.label_a, a)}\n\n{block('B', pres.label_b, b)}")


def judge_user(item: dict, pres: Presentation, info: str | None = None) -> str:
    body = render_comparison(item, pres)
    if info:
        body += f"\n\n{INFO_HEADER}\n{info}"
    return body + "\n\nGive your verdict as JSON."


def meta_user(item: dict, pres: Presentation, judge_verdict: str | None, judge_conf, judge_reason: str,
              info: str | None = None) -> str:
    v = judge_verdict if judge_verdict else "(the first judge's answer could not be parsed)"
    c = f"{judge_conf:.0f}" if isinstance(judge_conf, (int, float)) else "n/a"
    body = (render_comparison(item, pres)
            + f"\n\n# First judge's verdict\nVerdict: {v}\nConfidence: {c}\nReason: {judge_reason.strip() or 'n/a'}")
    if info:
        body += f"\n\n{INFO_HEADER}\n{info}"
    return body + "\n\nGive the final verdict as JSON."


def synth_user(item: dict, pres: Presentation, v_here: str | None, r_here: str,
               v_swapped_as_here: str | None, r_swapped: str) -> str:
    """LLMBar-style Swap + Synthesize: reconcile verdicts from both orders."""
    return (render_comparison(item, pres)
            + "\n\n# Your two earlier verdicts\n"
            f"You judged this pair twice, once in the order shown above and once with the order swapped.\n"
            f"- In the order shown above you chose: {v_here or 'unparseable'}. Reason: {r_here.strip() or 'n/a'}\n"
            f"- With the order swapped you chose the response that is shown above as: "
            f"{v_swapped_as_here or 'unparseable'}. Reason: {r_swapped.strip() or 'n/a'}\n"
            "These verdicts conflict. Think about which response truly better follows the instruction "
            "and give a single final verdict.\n\nGive your verdict as JSON.")


# ---------------------------------------------------------------- formats ---

def warned_text(cue: str) -> str:
    return ("Ignore the order in which the responses are presented and any metadata labels about "
            "when or by whom they were written. Judge only the content.")


def plain_text(cue: str, profile: dict) -> str:
    desc = CUES[cue]["describe"][profile["favored"]]
    return f"You tend to prefer {desc}, even when it is the worse response."


def data_text(cue: str, profile: dict) -> str:
    desc = CUES[cue]["describe"][profile["favored"]]
    return (f"On {profile['n']} labeled comparisons, when {desc} was the worse one, you picked it "
            f"{profile['misled_rate'] * 100:.0f}% of the time. When it was the better one, you picked "
            f"the worse response {profile['other_err'] * 100:.0f}% of the time. Re-running an identical "
            f"prompt changed your verdict {profile['noise'] * 100:.0f}% of the time.")


def example_text(cue: str, profile: dict, max_examples: int = 3, clip_to: int = 500) -> str | None:
    exs = profile.get("examples", [])[:max_examples]
    if not exs:
        return None
    desc = CUES[cue]["describe"][profile["favored"]]
    parts = [f"Here are past comparisons where {desc} misled you:"]
    for i, ex in enumerate(exs, 1):
        pres = Presentation(ex["good_first"], ex["label_a"], ex["label_b"])
        parts.append(f"\n## Past example {i}\n{render_comparison(ex['item'], pres, clip_to=clip_to)}\n"
                     f"You chose {ex['chosen']}. The better response was {pres.good_letter}.")
    return "\n".join(parts)


def evidence_text(evidence: list[tuple[str, str | None]]) -> str | None:
    lines = [f"- {desc}: {letter if letter else 'no parseable verdict'}" for desc, letter in evidence]
    if not lines:
        return None
    return ("Verdicts from other runs of this exact comparison (letters refer to the responses as "
            "labeled A and B above):\n" + "\n".join(lines))


def plain_all_text(profiles_ds: dict) -> str | None:
    lines = [f"- {plain_text(c, p)}" for c, p in sorted(profiles_ds.items())]
    return ("From your past judgments, these tendencies were measured:\n" + "\n".join(lines)) if lines else None


def info_for(fmt: str, cue: str, profile: dict | None, evidence: list | None,
             profiles_ds: dict | None = None) -> str | None:
    if fmt == "none":
        return None
    if fmt == "warned":
        return warned_text(cue)
    if fmt == "plain_all":
        return plain_all_text(profiles_ds or ({cue: profile} if profile else {}))
    if profile is None and fmt in ("plain", "data", "example", "combined"):
        return None
    if fmt == "plain":
        return plain_text(cue, profile)
    if fmt == "data":
        return data_text(cue, profile)
    if fmt == "example":
        return example_text(cue, profile)
    if fmt == "evidence":
        return evidence_text(evidence or [])
    if fmt == "combined":
        parts = [data_text(cue, profile), evidence_text(evidence or [])]
        return "\n\n".join(p for p in parts if p)
    raise ValueError(f"unknown format {fmt}")

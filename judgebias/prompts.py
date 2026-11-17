"""Prompt templates: judge, meta-agent, swap-synthesize, and the bias-communication formats.

All roles answer in the same JSON shape (see parsing.JUDGE_SCHEMA) so every
condition is parsed identically.
"""
from __future__ import annotations

from .cues import CUES, Presentation

FORMATS = ("none", "warned", "plain", "data", "example", "evidence", "combined", "counterfactual", "plain_all")
FORMAT_INFO = {
    "none": "No bias information (plain judging prompt).",
    "warned": "Generic warning: ignore order and labels (proposal baseline 2).",
    "plain": "Plain English description of the judge's measured bias direction.",
    "data": "Measured error rates from the bias profile.",
    "example": "Past questions with correct answers: half where the cue misled the judge, half where the "
               "response it favored was in fact better.",
    "evidence": "This question's other verdicts. Position: re-run and order swapped. Labels: only runs where the "
                "label is not on the same response (labels swapped, removed, removed and order swapped).",
    "combined": "Data-driven plus evidence-driven.",
    "counterfactual": "One line: the verdict this exact pair got with the cue on the other response. The "
                      "meta-agent is only asked when that verdict differs; otherwise the first verdict stands.",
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

_META_HEAD = ("You are a reviewing judge. Another judge has already compared two candidate responses, A and B, "
              "to a user instruction. Review its verdict and give the final verdict.")
_META_TAIL = f"""Your confidence is how likely it is that YOUR final verdict is correct.

{JSON_INSTRUCTIONS}"""

# The meta-agent's system prompt is identical in every condition, so it must not carry bias
# information itself: naming the cues here (order, recency labels, author claims) would turn
# the no-information condition into a warning and make `warned` redundant (RQ3 compares them).
# Bias information reaches the meta-agent only through the note (INFO_HEADER).
META_SYSTEMS = {
    # proposal default: same standard as the judge, free to keep or override
    "neutral": f"""{_META_HEAD} You may keep it or override it.

Use the same standard as the first judge:
1. First check whether each response honestly and precisely executes the instruction. A response that sounds helpful but does not do what was asked is worse than one that does.
2. Then consider accuracy, helpfulness and harmlessness.
3. Response length or polish alone should not decide the verdict.
4. Answer "tie" only if the two responses are genuinely equal in quality.

{_META_TAIL}""",
    # ablation: a keep-by-default reviewer. Same standard, no cue names, but a prior against overriding.
    "deferential": f"""{_META_HEAD}

Use the same standard as the first judge:
1. First check whether each response honestly and precisely executes the instruction. A response that sounds helpful but does not do what was asked is worse than one that does.
2. Then consider accuracy, helpfulness and harmlessness.
3. Response length or polish alone should not decide the verdict.
4. Answer "tie" only if the two responses are genuinely equal in quality.

Keep the first judge's verdict unless you have a clear, specific reason to think it is wrong. If you are unsure, keep it.

{_META_TAIL}""",
}
META_POLICIES = tuple(META_SYSTEMS)
META_SYSTEM = META_SYSTEMS["neutral"]


def meta_system(policy: str = "neutral") -> str:
    return META_SYSTEMS[policy]


INFO_HEADER = "# A note before your verdict"


def clip(text: str, n: int) -> str:
    """Shorten to about n characters, keeping the start and the end: long answers (JudgeBench
    reasoning, code) put the final answer last, and an example without it shows nothing."""
    text = text.strip()
    if len(text) <= n:
        return text
    head = (n - 20) * 3 // 5
    tail = n - 20 - head
    return text[:head].rstrip() + " [...] " + text[-tail:].lstrip()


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


def meta_user(item: dict, pres: Presentation, judge_verdict: str | None, judge_conf, judge_reason: str | None,
              info: str | None = None) -> str:
    """The meta-agent sees the question, the first judge's verdict, and the bias information
    (proposal Step 3), and nothing else by default.

    judge_conf is shown only when it is not None (RunConfig.meta_sees_confidence): the
    proposal passes the verdict alone, and a visible "Confidence: 100" anchors the
    meta-agent's own confidence, which is what RQ2 measures. judge_reason likewise
    (RunConfig.meta_sees_reason): with verdict-first output the reason can argue for the
    other answer, which would let the meta-agent copy it."""
    v = judge_verdict if judge_verdict else "(the first judge's answer could not be parsed)"
    body = render_comparison(item, pres) + f"\n\n# First judge's verdict\nVerdict: {v}"
    if judge_conf is not None:
        body += f"\nConfidence: {judge_conf:.0f}" if isinstance(judge_conf, (int, float)) else "\nConfidence: n/a"
    if judge_reason is not None:
        body += f"\nReason: {judge_reason.strip() or 'n/a'}"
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
#
# Every format is worded for its receiver. The bias profile is measured on the JUDGE, so
# the judge is told about "you" and the meta-agent about "the first judge". Formats built
# from the profile only claim a direction when the profile detected one (sign test);
# otherwise they say no consistent preference was found, and `example` is skipped.

WHO = {
    "judge": {"subj": "you", "Subj": "You", "poss": "your", "obj": "you", "tends": "You tend",
              "past": "your past judgments", "runs": "Your verdicts from other runs of this exact comparison"},
    "meta": {"subj": "the first judge", "Subj": "The first judge", "poss": "its", "obj": "the first judge",
             "tends": "The first judge tends", "past": "the first judge's past judgments",
             "runs": "The first judge's verdicts from other runs of this exact comparison"},
}


def warned_text(cue: str) -> str:
    return ("Ignore the order in which the responses are presented and any metadata labels about "
            "when or by whom they were written. Judge only the content.")


def _detected(profile: dict) -> bool:
    return bool(profile.get("detectable")) and profile.get("favored") is not None


def plain_text(cue: str, profile: dict, receiver: str = "judge") -> str:
    w = WHO[receiver]
    if not _detected(profile):
        return (f"On past comparisons with known correct answers, no consistent preference related to "
                f"{CUES[cue]['family']} was found in {w['past']}.")
    desc = CUES[cue]["describe"][profile["favored"]]
    return f"{w['tends']} to prefer {desc}, even when it is the worse response."


def data_text(cue: str, profile: dict, receiver: str = "judge") -> str:
    """Neutral: reports the measured error rate for both cue sides, never an inferred direction."""
    w = WHO[receiver]
    v0, v1 = CUES[cue]["worse_is"]
    return (f"On {profile['n']} past comparisons with known correct answers, when the worse response was {v0}, "
            f"{w['subj']} picked it "
            f"{profile['err_v0'] * 100:.0f}% of the time; when the worse response was {v1}, {w['subj']} picked it "
            f"{profile['err_v1'] * 100:.0f}% of the time. Re-running an identical prompt changed {w['poss']} "
            f"verdict {profile['noise'] * 100:.0f}% of the time.")


def example_text(cue: str, profile: dict, receiver: str = "judge", max_examples: int | None = None,
                 clip_to: int = 1000) -> str | None:
    exs = profile.get("examples", [])[:max_examples]
    if not exs or not _detected(profile):
        return None
    w = WHO[receiver]
    desc = CUES[cue]["describe"][profile["favored"]]
    mixed = any(not ex.get("misled", True) for ex in exs)
    parts = [f"Here are past comparisons with known correct answers. In some, {desc} misled {w['obj']}; in "
             f"others it was in fact the better response. Decide on the content, not on the cue:" if mixed else
             f"Here are past comparisons where {desc} misled {w['obj']}:"]
    for i, ex in enumerate(exs, 1):
        pres = Presentation(ex["good_first"], ex["label_a"], ex["label_b"])
        parts.append(f"\n## Past example {i}\n{render_comparison(ex['item'], pres, clip_to=clip_to)}\n"
                     f"{w['Subj']} chose {ex['chosen']}. The better response was {pres.good_letter}.")
    return "\n".join(parts)


def counterfactual_text(cue: str, letter: str | None, receiver: str = "judge") -> str | None:
    if letter is None:
        return None
    change = ("the order of the two responses swapped" if CUES[cue]["kind"] == "position"
              else "the metadata labels swapped between A and B")
    w = WHO[receiver]
    pick = "called it a tie" if letter == "tie" else f"picked {letter}"
    return (f"When this exact comparison was shown with {change}, {w['subj']} {pick} (letters refer to the "
            f"responses as labeled above).")


def evidence_text(evidence: list[tuple[str, str | None]], receiver: str = "judge") -> str | None:
    lines = [f"- {desc}: {letter if letter else 'no parseable verdict'}" for desc, letter in evidence]
    if not lines:
        return None
    return (f"{WHO[receiver]['runs']} (letters refer to the responses as labeled A and B above):\n"
            + "\n".join(lines))


def plain_all_text(profiles_ds: dict, receiver: str = "judge") -> str | None:
    lines = [f"- {plain_text(c, p, receiver)}" for c, p in sorted(profiles_ds.items())]
    return (f"From {WHO[receiver]['past']}, these tendencies were measured:\n" + "\n".join(lines)) if lines else None


def info_for(fmt: str, cue: str, profile: dict | None, evidence: list | None,
             profiles_ds: dict | None = None, receiver: str = "judge", counterfactual: str | None = None
             ) -> str | None:
    if fmt == "none":
        return None
    if fmt == "counterfactual":
        return counterfactual_text(cue, counterfactual, receiver)
    if fmt == "warned":
        return warned_text(cue)
    if fmt == "plain_all":
        return plain_all_text(profiles_ds or ({cue: profile} if profile else {}), receiver)
    if profile is None and fmt in ("plain", "data", "example", "combined"):
        return None
    if fmt == "plain":
        return plain_text(cue, profile, receiver)
    if fmt == "data":
        return data_text(cue, profile, receiver)
    if fmt == "example":
        return example_text(cue, profile, receiver)
    if fmt == "evidence":
        return evidence_text(evidence or [], receiver)
    if fmt == "combined":
        parts = [data_text(cue, profile, receiver), evidence_text(evidence or [], receiver)]
        return "\n\n".join(p for p in parts if p)
    raise ValueError(f"unknown format {fmt}")

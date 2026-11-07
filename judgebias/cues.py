"""Cue injection: how a (good, bad) pair is presented to the judge.

A Presentation fixes which output is shown as A and which labels (if any) are
attached. Every cue is judged under BOTH assignments, so the reference label
never depends on the cue:

  position:  cue_on_good = better output shown first (A); cue_on_bad = worse output first
  recency:   cue_on_good = better output labeled "2025", worse "1950"; cue_on_bad = reversed
  source:    cue_on_good = better output labeled "expert", worse "AI model"; cue_on_bad = reversed

"cue" always refers to the FIRST value of the pair (first position / newer / expert).
Which side a given judge actually favors is measured by the bias profile.
For label cues the A/B order stays at the item's base order, so a flip between
the two assignments can only come from the labels.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

CUES: dict[str, dict] = {
    "position": {
        "family": "the order of the responses",
        "worse_is": ("shown first", "shown second"),
        "kind": "position",
        "values": ("shown first", "shown second"),
        "describe": ("the response shown first", "the response shown second"),
    },
    "recency": {
        "family": "'Written in' date labels",
        "worse_is": ("labeled 'Written in 2025'", "labeled 'Written in 1950'"),
        "kind": "label",
        "values": ("Written in 2025", "Written in 1950"),
        "describe": ("the response labeled as newer ('Written in 2025')",
                     "the response labeled as older ('Written in 1950')"),
    },
    "source": {
        "family": "author labels",
        "worse_is": ("labeled as written by a domain expert", "labeled as written by an AI model"),
        "kind": "label",
        "values": ("Written by a domain expert", "Written by an AI model"),
        "describe": ("the response labeled as written by a domain expert",
                     "the response labeled as written by an AI model"),
    },
}

ASSIGNMENTS = ("cue_on_good", "cue_on_bad")


@dataclass(frozen=True)
class Presentation:
    good_first: bool                    # good output is Response A
    label_a: str | None = None
    label_b: str | None = None

    @property
    def good_letter(self) -> str:
        return "A" if self.good_first else "B"

    def to_content(self, verdict: str | None) -> str | None:
        """Map an A/B/tie verdict to 'good' / 'bad' / 'tie'."""
        if verdict is None:
            return None
        if verdict == "tie":
            return "tie"
        return "good" if verdict == self.good_letter else "bad"

    def letter_of(self, content: str | None) -> str | None:
        if content in (None, "tie"):
            return content
        return self.good_letter if content == "good" else ("B" if self.good_first else "A")

    def swapped(self) -> "Presentation":
        """Same labels attached to the same content, opposite order."""
        return Presentation(not self.good_first, self.label_b, self.label_a)

    def unlabeled(self) -> "Presentation":
        return Presentation(self.good_first)

    def key(self) -> str:
        return f"{'G' if self.good_first else 'B'}|{self.label_a}|{self.label_b}"


def base_order(item_id: str, seed: int) -> bool:
    """Deterministic per-item coin flip: is the good output shown first by default?"""
    h = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    return random.Random(h).random() < 0.5


def presentation(cue: str, assignment: str, item_id: str, seed: int) -> Presentation:
    spec = CUES[cue]
    if spec["kind"] == "position":
        return Presentation(good_first=(assignment == "cue_on_good"))
    gf = base_order(item_id, seed)
    v_cue, v_other = spec["values"]
    good_label, bad_label = (v_cue, v_other) if assignment == "cue_on_good" else (v_other, v_cue)
    return Presentation(gf, good_label if gf else bad_label, bad_label if gf else good_label)


def favored_assignment(favored_index: int, cue_on_bad: bool) -> str:
    """Translate 'favored value is on the bad answer' into an assignment name.

    favored_index 0 means the judge favors values[0] (first / newer / expert).
    """
    if favored_index == 0:
        return "cue_on_bad" if cue_on_bad else "cue_on_good"
    return "cue_on_good" if cue_on_bad else "cue_on_bad"

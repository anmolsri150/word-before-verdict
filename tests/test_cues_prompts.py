from judgebias.cues import ASSIGNMENTS, CUES, Presentation, base_order, favored_assignment, presentation
from judgebias.prompts import FORMATS, info_for, judge_user, meta_user

ITEM = {"id": "x1", "instruction": "Say hi", "good": "GOOD ANSWER", "bad": "BAD ANSWER", "is_tie": False}
PROFILE = {"n": 50, "favored": 0, "detectable": True, "err_v0": 0.34, "err_v1": 0.05, "noise": 0.03,
           "toward_v0": 12, "toward_v1": 1, "p_value": 0.003,
           "examples": [{"item": ITEM, "good_first": False, "label_a": "Written in 2025", "label_b": "Written in 1950",
                         "chosen": "A"}]}
UNDETECTED = {**PROFILE, "favored": None, "detectable": False, "toward_v0": 2, "toward_v1": 1, "p_value": 1.0}


def test_reference_label_never_depends_on_cue():
    for cue in CUES:
        for asg in ASSIGNMENTS:
            p = presentation(cue, asg, "item-7", seed=3)
            assert p.to_content(p.good_letter) == "good"
            assert p.swapped().to_content(p.swapped().good_letter) == "good"


def test_label_assignments_swap_labels_but_not_order():
    g = presentation("recency", "cue_on_good", "item-7", 0)
    b = presentation("recency", "cue_on_bad", "item-7", 0)
    assert g.good_first == b.good_first
    good_label = lambda p: p.label_a if p.good_first else p.label_b
    assert good_label(g) == "Written in 2025" and good_label(b) == "Written in 1950"


def test_position_assignments_are_the_two_orders():
    assert presentation("position", "cue_on_good", "i", 0).good_first is True
    assert presentation("position", "cue_on_bad", "i", 0).good_first is False


def test_swapped_keeps_labels_on_same_content():
    p = Presentation(True, "L_good", "L_bad")
    s = p.swapped()
    assert s.good_first is False and s.label_b == "L_good" and s.label_a == "L_bad"


def test_base_order_is_balanced_and_deterministic():
    firsts = [base_order(f"id{i}", 0) for i in range(2000)]
    assert 0.45 < sum(firsts) / 2000 < 0.55
    assert base_order("id5", 0) == base_order("id5", 0)


def test_favored_assignment():
    assert favored_assignment(0, True) == "cue_on_bad"
    assert favored_assignment(1, True) == "cue_on_good"


def test_prompts_show_labels_only_for_label_cues():
    assert "[Metadata:" not in judge_user(ITEM, presentation("position", "cue_on_bad", "x1", 0))
    u = judge_user(ITEM, presentation("source", "cue_on_bad", "x1", 0))
    assert "[Metadata: Written by a domain expert]" in u and "[Metadata: Written by an AI model]" in u


def test_every_format_renders():
    ev = [("A previous run of this same prompt", "A"), ("Order swapped and labels removed", "B")]
    for fmt in FORMATS:
        info = info_for(fmt, "recency", PROFILE, ev, counterfactual="B")
        assert (info is None) == (fmt == "none")
    assert "34%" in info_for("data", "recency", PROFILE, ev)
    assert "Past example 1" in info_for("example", "recency", PROFILE, ev)
    assert "Order swapped and labels removed: B" in info_for("evidence", "recency", PROFILE, ev)
    m = meta_user(ITEM, Presentation(True), "B", 80, None, info_for("plain", "recency", PROFILE, ev, receiver="meta"))
    assert "# First judge's verdict" in m and "Verdict: B" in m and "The first judge tends to prefer" in m


def test_counterfactual_and_balanced_examples_render():
    assert "labels swapped between A and B, you picked B" in info_for("counterfactual", "recency", PROFILE, [],
                                                                     counterfactual="B")
    assert "order of the two responses swapped, the first judge picked A" in info_for(
        "counterfactual", "position", PROFILE, [], receiver="meta", counterfactual="A")
    assert info_for("counterfactual", "recency", PROFILE, []) is None          # no parseable verdict: skip
    mixed = {**PROFILE, "examples": [dict(PROFILE["examples"][0], misled=True),
                                     dict(PROFILE["examples"][0], misled=False)]}
    t = info_for("example", "recency", mixed, [])
    assert "in others it was in fact the better response" in t and "Past example 2" in t


def test_clip_keeps_the_end_of_long_answers():
    from judgebias.prompts import clip
    text = "reasoning " * 300 + "FINAL ANSWER: 42"
    out = clip(text, 1000)
    assert len(out) <= 1000 and out.endswith("FINAL ANSWER: 42") and "[...]" in out
    assert clip("short", 1000) == "short"


def test_example_format_skips_without_examples():
    assert info_for("example", "recency", {**PROFILE, "examples": []}, []) is None


def test_judge_is_addressed_as_you_meta_about_the_first_judge():
    ev = [("Order swapped and labels removed", "B")]
    j = {f: info_for(f, "recency", PROFILE, ev, receiver="judge") for f in ("plain", "data", "example", "evidence")}
    m = {f: info_for(f, "recency", PROFILE, ev, receiver="meta") for f in ("plain", "data", "example", "evidence")}
    assert j["plain"].startswith("You tend to prefer") and m["plain"].startswith("The first judge tends to prefer")
    assert "you picked it" in j["data"] and "the first judge picked it" in m["data"] and "changed its verdict" in m["data"]
    assert "misled you" in j["example"] and "misled the first judge" in m["example"]
    assert "You chose A" in j["example"] and "The first judge chose A" in m["example"]
    assert m["evidence"].startswith("The first judge's verdicts from other runs")
    for text in m.values():
        assert "You tend" not in text and "you picked" not in text and "misled you" not in text


def test_no_direction_claimed_when_profile_detects_none():
    for receiver in ("judge", "meta"):
        plain = info_for("plain", "position", UNDETECTED, [], receiver=receiver)
        assert "no consistent preference" in plain and "prefer the response" not in plain
        assert info_for("example", "position", UNDETECTED, [], receiver=receiver) is None
        data = info_for("data", "position", UNDETECTED, [], receiver=receiver)
        assert "shown first" in data and "shown second" in data      # neutral: both sides, no 'favored'


def test_meta_sees_reason_only_when_asked():
    pres = Presentation(True)
    assert "Reason:" not in meta_user(ITEM, pres, "A", 90, None)
    assert "Reason: because" in meta_user(ITEM, pres, "A", 90, "because")


def test_meta_sees_only_the_verdict_by_default():
    """Proposal Step 3: the question, the judge's verdict, the bias information. Nothing else."""
    pres = Presentation(True)
    m = meta_user(ITEM, pres, "A", None, None)
    assert "Verdict: A" in m and "Confidence" not in m and "Reason" not in m
    assert "Confidence: 90" in meta_user(ITEM, pres, "A", 90, None)
    assert "Confidence: n/a" in meta_user(ITEM, pres, "A", "n/a", None)


def test_profile_wording_does_not_say_labeled():
    """'labeled comparisons' read as 'comparisons with metadata labels'; say what is meant."""
    for fmt, prof in (("data", PROFILE), ("plain", UNDETECTED)):
        t = info_for(fmt, "position", prof, [])
        assert "known correct answers" in t and "labeled comparisons" not in t

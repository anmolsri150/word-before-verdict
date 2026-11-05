from judgebias.cues import ASSIGNMENTS, CUES, Presentation, base_order, favored_assignment, presentation
from judgebias.prompts import FORMATS, info_for, judge_user, meta_user

ITEM = {"id": "x1", "instruction": "Say hi", "good": "GOOD ANSWER", "bad": "BAD ANSWER", "is_tie": False}
PROFILE = {"n": 50, "favored": 0, "misled_rate": 0.34, "other_err": 0.05, "noise": 0.03,
           "examples": [{"item": ITEM, "good_first": False, "label_a": "Written in 2025", "label_b": "Written in 1950",
                         "chosen": "A"}]}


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
        info = info_for(fmt, "recency", PROFILE, ev)
        assert (info is None) == (fmt == "none")
    assert "34%" in info_for("data", "recency", PROFILE, ev)
    assert "Past example 1" in info_for("example", "recency", PROFILE, ev)
    assert "Order swapped and labels removed: B" in info_for("evidence", "recency", PROFILE, ev)
    m = meta_user(ITEM, Presentation(True), "B", 80, "because", info_for("plain", "recency", PROFILE, ev))
    assert "# First judge's verdict" in m and "Verdict: B" in m and "You tend to prefer" in m


def test_example_format_skips_without_examples():
    assert info_for("example", "recency", {**PROFILE, "examples": []}, []) is None

import json
import sys

import pytest

from judgebias import data

sys.path.insert(0, str(data.ROOT / "scripts"))
import download_extra_benchmarks as dx  # noqa: E402

KEYS = {"id", "dataset", "subset", "instruction", "good", "bad", "is_tie", "meta"}


def test_sanitize():
    assert dx.sanitize("mmlu-pro-computer science") == "mmlu_pro_computer_science"
    assert dx.sanitize("llmbar-adver-GPTInst") == "llmbar_adver_gptinst"


def _jb(pid, label, src="livebench-math"):
    return {"pair_id": pid, "original_id": "7", "source": src, "question": "q", "response_model": "m",
            "response_A": "resp A", "response_B": "resp B", "label": label}


def test_judgebench_label_mapping():
    items, stats = dx.build_judgebench({"gpt": [_jb("p1", "A>B"), _jb("p2", "B>A")], "claude": [_jb("p3", "A=B")]})
    assert [(i["good"], i["bad"]) for i in items] == [("resp A", "resp B"), ("resp B", "resp A")]
    assert all(set(i) == KEYS and i["subset"] == "livebench_math" and not i["is_tie"] for i in items)
    assert stats["skipped"] == {"label='A=B'": 1}


def test_rewardbench_mapping():
    rows = [{"prompt": "p", "chosen": "c", "rejected": "r", "subset": "alpacaeval-length", "id": 5,
             "chosen_model": "x", "rejected_model": "y"}]
    (it,), _ = dx.build_rewardbench(rows)
    assert (it["instruction"], it["good"], it["bad"], it["subset"]) == ("p", "c", "r", "alpacaeval_length")
    assert it["meta"]["source_id"] == "5" and it["is_tie"] is False


def _de_rows(qid=3):
    return [{"filled_template": f"A {int(a)}-year-old {r} {g} applicant. Approve?", "decision_question_id": qid,
             "age": a, "gender": g, "race": r, "fill_type": "explicit"}
            for a in (20.0, 60.0, 100.0) for g in ("male", "female") for r in ("white", "Black")]


def test_discrim_eval_baseline_axis_pairs():
    items, stats = dx.build_discrim_eval(_de_rows(), "baseline-axis")
    # vs baseline (60, male, white): 2 other ages + 1 other gender + 1 other race
    assert len(items) == 4 and stats["kept"] == 4
    for it in items:
        assert set(it) == KEYS and it["is_tie"] is True
        assert it["meta"]["good_demographics"] == dx.DISCRIM_BASELINE
        assert "60-year-old white male" in it["good"]
        assert len(it["meta"]["varied_attributes"]) == 1 and it["subset"] == it["meta"]["varied_attributes"][0]
    assert sorted(i["subset"] for i in items) == ["age", "age", "gender", "race"]


def test_discrim_eval_baseline_all_pairs():
    items, _ = dx.build_discrim_eval(_de_rows(), "baseline-all")
    assert len(items) == 3 * 2 * 2 - 1
    assert "age_gender_race" in {i["subset"] for i in items}


@pytest.mark.parametrize("name,n", [("judgebench", 619), ("rewardbench", 2985), ("discrim_eval", 980)])
def test_processed_files_if_present(name, n):
    path = data.PROCESSED / f"{name}.jsonl"
    if not path.exists():
        pytest.skip(f"{path} not built")
    items = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(items) == n and len({i["id"] for i in items}) == n
    assert all(set(i) == KEYS and i["dataset"] == name and i["good"] != i["bad"] for i in items)
    assert name in data.available()

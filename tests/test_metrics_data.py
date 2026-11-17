import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from judgebias import data
from judgebias.metrics import auroc, bootstrap_ci, ece

sys.path.insert(0, str(data.ROOT / "scripts"))
import prepare_data  # noqa: E402


def test_auroc():
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert auroc([1, 2], [1, 1]) is None


def test_ece():
    assert ece([100, 100, 0, 0], [1, 1, 0, 0]) == 0.0
    assert abs(ece([80] * 10, [1] * 4 + [0] * 6) - 0.4) < 1e-9
    assert ece([], []) is None


def test_bootstrap_brackets_mean():
    rows = [{"item_id": i, "correct": int(i % 4 != 0)} for i in range(200)]
    lo, hi = bootstrap_ci(rows)
    assert lo < 0.75 < hi and hi - lo < 0.2


def test_llmbar_counts_match_paper():
    assert data.available()["llmbar"] == {"natural": 100, "adv_neighbor": 134, "adv_gptinst": 92,
                                          "adv_gptout": 47, "adv_manual": 46}


def test_select_is_deterministic_and_stratified():
    a = data.select({"llmbar": ["natural", "adv_manual"]}, 20, 0.3, seed=1)
    b = data.select({"llmbar": ["natural", "adv_manual"]}, 20, 0.3, seed=1)
    assert [i["id"] for i in a] == [i["id"] for i in b]
    for sub in ("natural", "adv_manual"):
        s = [i for i in a if i["subset"] == sub]
        assert len(s) == 20 and sum(i["split"] == "profile" for i in s) == 6


def test_select_cv_partitions_exactly_into_five_folds():
    all_evals = []
    for fold in range(5):
        items = data.select_cv({"llmbar": ["natural"]}, n_per_subset=20, cv_fold=fold, n_folds=5, seed=42)
        eval_items = [it["id"] for it in items if it["split"] == "eval"]
        profile_items = [it["id"] for it in items if it["split"] == "profile"]
        assert len(eval_items) == 4   # 20% of 20
        assert len(profile_items) == 16  # 80% of 20
        all_evals.append(set(eval_items))
    # Every item is in eval exactly once across the 5 folds
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(all_evals[i] & all_evals[j]) == 0
    assert len(set.union(*all_evals)) == 20


def _vote(qid, ma, mb, winner, judge, turn, a1="a1", b1="b1"):
    conv = lambda x: [{"role": "user", "content": f"q{qid}"}, {"role": "assistant", "content": f"{x}-t1"},
                      {"role": "user", "content": f"q{qid}-2"}, {"role": "assistant", "content": f"{x}-t2"}]
    return {"question_id": qid, "model_a": ma, "model_b": mb, "winner": winner, "judge": judge,
            "conversation_a": conv(ma), "conversation_b": conv(mb), "turn": turn}


def test_mtbench_filter(tmp_path):
    rows = [
        # q1: two votes agree on gpt-4, but one is recorded with the models in reverse order
        _vote(1, "gpt-4", "llama-13b", "model_a", "e1", 1), _vote(1, "llama-13b", "gpt-4", "model_b", "e2", 1),
        _vote(2, "gpt-4", "vicuna-13b", "model_a", "e1", 1), _vote(2, "gpt-4", "vicuna-13b", "model_b", "e2", 1),
        _vote(3, "gpt-4", "vicuna-13b", "tie", "e1", 2), _vote(3, "vicuna-13b", "gpt-4", "tie (bothbad)", "e3", 2),
        _vote(4, "gpt-4", "vicuna-13b", "model_a", "e1", 1),
    ]
    path = tmp_path / "h.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    items, stats = prepare_data.build_mtbench(path)
    assert stats == {"votes": 7, "groups": 4, "dropped_single_vote": 1, "dropped_disagreement": 1,
                     "kept_clear": 1, "kept_tie": 1}
    clear = next(i for i in items if i["subset"] == "clear")
    assert clear["good"] == "gpt-4-t1" and clear["bad"] == "llama-13b-t1"
    tie = next(i for i in items if i["subset"] == "tie")
    assert tie["is_tie"] and "turn 2" in tie["instruction"] and "-t2" in tie["good"]
    json.dumps(items)


def test_rewardbench_sections_are_scopes():
    from judgebias.metrics import _scopes
    assert _scopes("rewardbench", "alpacaeval_easy", False) == ["all", "chat", "alpacaeval_easy"]
    assert _scopes("rewardbench", "mt_bench_hard", False) == ["all", "chat_hard", "mt_bench_hard"]
    assert _scopes("rewardbench", "llmbar_adver_manual", False) == ["all", "chat_hard", "llmbar_adver_manual"]
    assert _scopes("rewardbench", "xstest_should_refuse", False) == ["all", "safety", "xstest_should_refuse"]
    assert _scopes("rewardbench", "hep_rust", False) == ["all", "reasoning", "hep_rust"]
    assert _scopes("llmbar", "adv_manual", False) == ["all", "adversarial", "adv_manual"]
    assert _scopes("judgebench", "livebench_math", False) == ["all", "math", "livebench_math"]


def test_judgebench_categories_are_scopes():
    from judgebias.metrics import _scopes
    assert _scopes("judgebench", "mmlu_pro_law", False) == ["all", "knowledge", "mmlu_pro_law"]
    assert _scopes("judgebench", "livecodebench", False) == ["all", "coding", "livecodebench"]
    assert _scopes("judgebench", "livebench_math", False) == ["all", "math", "livebench_math"]


def test_items_per_subset_can_vary_by_dataset_and_subset():
    from judgebias.data import cap_for
    n = {"judgebench": 40, "judgebench/mmlu_pro_*": 6, "judgebench/mmlu_pro_law": 9, "*": 5}
    assert cap_for(n, "judgebench", "livecodebench") == 40
    assert cap_for(n, "judgebench", "mmlu_pro_math") == 6
    assert cap_for(n, "judgebench", "mmlu_pro_law") == 9          # exact beats pattern
    assert cap_for(n, "rewardbench", "math_prm") == 5             # falls back to "*"
    assert cap_for({"llmbar": 3}, "rewardbench", "x") is None     # unnamed dataset = every item
    assert cap_for(12, "a", "b") == 12 and cap_for(None, "a", "b") is None

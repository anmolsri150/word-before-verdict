import asyncio
import threading
from collections import Counter

import pytest

from judgebias import data
from judgebias.config import RunConfig
from judgebias.engine import RunAborted, RunCancelled, Runner, estimate
from judgebias.providers import LLMResponse, ModelSettings
from judgebias.store import Store


def cfg(**kw):
    base = dict(name="t", datasets={"llmbar": ["natural", "adv_neighbor"]}, n_per_subset=12,
                judge=ModelSettings("mock", "biased-judge-v1"), concurrency=8,
                profile_mode="split")     # these tests check the profile / eval split; cv has its own tests
    base.update(kw)
    c = RunConfig(**base)
    c.validate()
    return c


def run(store, c):
    rid = store.create_run(c.name, c.to_dict())
    r = Runner(store, rid, c)
    return rid, r, asyncio.run(r.run())


def test_full_pipeline_and_row_counts(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg()
    rid, runner, m = run(store, c)
    assert store.get_run(rid)["status"] == "done"
    rows = store.get_evals(rid, limit=100000)
    n_eval = m["n_items"]["eval"]
    per = Counter((r["cue"], r["receiver"], r["condition"]) for r in rows)
    for cue in c.cues:
        for f in c.formats:
            # 'example' is skipped when the profile detects no bias for that cue
            assert per[(cue, "meta", f)] == 2 * n_eval or f == "example"
            assert per[(cue, "judge", f)] == 2 * n_eval or f == "example"
        for b in c.baselines:
            expected = 0 if (b == "blind" and cue == "position") else 2 * n_eval  # nothing to blind
            assert per[(cue, "judge", b)] == expected
    assert per[("nocue", "judge", "none")] == n_eval
    assert all(r["split"] == "eval" for r in rows)
    # every metrics row has an accuracy in [0, 1]
    assert all(0 <= t["accuracy"] <= 1 for t in m["table"] if t["n"])
    # profile was built per cue from the profile split only
    assert set(m["profiles"]["llmbar"]) == set(c.cues)


def test_metrics_recover_planted_bias(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    _, _, m = run(store, cfg(n_per_subset=40))
    t = {(r["scope"], r["cue"], r["receiver"], r["condition"]): r for r in m["table"] if r["dataset"] == "llmbar"}
    for cue in ("recency", "source"):
        plain = t[("all", cue, "judge", "none")]
        assert plain["cue_pull"] > 0.1                     # mock favors 2025 / expert labels
        assert t[("all", cue, "judge", "evidence")]["cue_pull"] < plain["cue_pull"]
        assert t[("all", cue, "judge", "warned")]["tie_rate"] > plain["tie_rate"] + 0.1  # over-correction


def test_meta_reviews_the_same_cached_judge_verdict(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    rid, _, _ = run(store, cfg(cues=["recency"], formats=["none", "plain", "evidence"], baselines=[]))
    rows = store.get_evals(rid, {"receiver": "meta"}, limit=100000)
    by = {}
    for r in rows:
        by.setdefault((r["item_id"], r["assignment"]), set()).add(r["judge_call_key"])
    assert by and all(len(keys) == 1 for keys in by.values())


def test_cache_makes_rerun_free(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["position"], formats=["none", "plain"])
    _, r1, _ = run(store, c)
    assert r1.prog["new_calls"] > 0
    _, r2, m2 = run(store, c)
    assert r2.prog["new_calls"] == 0 and m2["usage"]["cached_calls"] > 0


def test_cancel(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg()
    rid = store.create_run("c", c.to_dict())
    ev = threading.Event()
    ev.set()
    with pytest.raises(RunCancelled):
        asyncio.run(Runner(store, rid, c, ev).run())
    assert store.get_run(rid)["status"] == "cancelled"


def test_abort_when_calls_fail(tmp_path, monkeypatch):
    store = Store(tmp_path / "db.sqlite")
    c = cfg()
    rid = store.create_run("bad key", c.to_dict())
    runner = Runner(store, rid, c)

    async def broken(system, user, nonce=0):
        return LLMResponse(None, error="AuthenticationError: invalid x-api-key")
    monkeypatch.setattr(runner.judge, "complete", broken)
    with pytest.raises(RunAborted):
        asyncio.run(runner.run())
    r = store.get_run(rid)
    assert r["status"] == "failed" and "invalid x-api-key" in r["error"]
    # failed calls are not served from cache on resume
    assert runner.prog["new_calls"] < 60


def test_estimate():
    e = estimate(cfg())
    assert e["total"] == e["probes"] + e["interventions"] + e["synth_max"] and e["items"] == 24


def test_api_failures_are_excluded_not_counted_wrong(tmp_path, monkeypatch):
    """Regression for run 4: a failed judge call made the meta-agent look better."""
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["position"], formats=["none", "warned"], baselines=["swap_tie"], n_per_subset=10)
    rid = store.create_run("flaky", c.to_dict())
    runner = Runner(store, rid, c)
    real = runner.judge.complete
    calls = {"n": 0}

    async def flaky(system, user, nonce=0):
        calls["n"] += 1
        if calls["n"] % 9 == 0 and "First judge" not in user:
            return LLMResponse(None, error="gave up after retries: 429 RESOURCE_EXHAUSTED")
        return await real(system, user, nonce)
    monkeypatch.setattr(runner.judge, "complete", flaky)
    m = asyncio.run(runner.run())
    rows = store.get_evals(rid, limit=100000)
    failed = [r for r in rows if r["extra"]["api_error"]]
    assert failed, "expected some rows to depend on a failed call"
    # every meta row whose judge call failed is marked, so it can't count as a meta 'win'
    for r in rows:
        if r["receiver"] == "meta" and r["extra"].get("judge_verdict") is None:
            assert r["extra"]["api_error"]
    t = {(x["scope"], x["cue"], x["receiver"], x["condition"]): x for x in m["table"] if x["dataset"] == "llmbar"}
    plain = t[("all", "position", "judge", "none")]
    assert plain["api_failed"] > 0 and plain["n"] + plain["api_failed"] == 2 * m["n_items"]["eval"]
    assert any("failed after retries" in n for n in m["notes"])


def test_paired_delta_and_blind_baseline(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    _, _, m = run(store, cfg(n_per_subset=30, cues=["recency"], formats=["none", "warned", "evidence"]))
    t = {(x["scope"], x["cue"], x["receiver"], x["condition"]): x for x in m["table"] if x["dataset"] == "llmbar"}
    w = t[("all", "recency", "judge", "warned")]
    assert w["delta_lo"] <= w["delta_vs_none"] <= w["delta_hi"]
    assert abs(w["delta_vs_none"] - (w["accuracy"] - t[("all", "recency", "judge", "none")]["accuracy"])) < 1e-9
    assert ("all", "recency", "judge", "blind") in t


def test_presets_validate_and_are_small():
    from judgebias.config import PRESETS, preset_config
    for name in PRESETS:
        c = RunConfig.from_dict(preset_config(name))
        if name.startswith("demo_") and c.judge.provider != "mock":
            assert estimate(c)["total"] < 700, name


def test_pause_partial_results_then_resume_without_resending(tmp_path, monkeypatch):
    c = cfg(cues=["position", "recency"], formats=["none", "warned", "evidence"], n_per_subset=10)

    # reference: how many distinct calls an uninterrupted run makes
    ref_store = Store(tmp_path / "ref.sqlite")
    _, ref, _ = run(ref_store, c)
    unique_calls = ref.prog["new_calls"]

    store = Store(tmp_path / "db.sqlite")
    rid = store.create_run("pausable", c.to_dict())
    runner = Runner(store, rid, c)
    real = runner.judge.complete
    sent = {"n": 0}

    async def counting(system, user, nonce=0):
        sent["n"] += 1
        if sent["n"] == unique_calls // 2:
            runner.cancel.set()          # what the Pause button does
        return await real(system, user, nonce)
    monkeypatch.setattr(runner.judge, "complete", counting)
    with pytest.raises(RunCancelled):
        asyncio.run(runner.run())
    first_batch = runner.prog["new_calls"]

    # partial results from the cache only
    snap = Runner(store, rid, c, snapshot=True, final_status="paused")
    m = asyncio.run(snap.run())
    assert store.get_run(rid)["status"] == "paused"
    assert m["partial"] and 0 < m["coverage"] < 1
    assert any(r.get("pending") for r in m["table"])
    assert snap.prog["new_calls"] == 0                     # a snapshot never calls the API

    # resume finishes the run and sends only what is missing
    r2 = Runner(store, rid, c)
    m2 = asyncio.run(r2.run())
    assert store.get_run(rid)["status"] == "done" and not m2["partial"]
    assert first_batch + r2.prog["new_calls"] == unique_calls
    assert all(not r.get("pending") for r in m2["table"])


def test_cache_never_crosses_models_and_dedup_is_counted_separately(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    base = dict(cues=["position", "recency"], formats=["none"], baselines=[], receivers=["judge"], n_per_subset=6)
    _, r1, _ = run(store, cfg(**base))
    assert r1.prog["cached"] == 0 and r1.prog["dedup"] > 0     # first run: only in-run reuse
    _, r2, _ = run(store, cfg(**base, judge=ModelSettings("mock", "another-model")))
    assert r2.prog["cached"] == 0                               # a different model never reuses replies
    assert r2.prog["new_calls"] == r1.prog["new_calls"]
    _, r3, _ = run(store, cfg(**base))
    assert r3.prog["new_calls"] == 0 and r3.prog["cached"] > 0  # same model again: all from cache


def test_meta_prompts_follow_the_proposal(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none", "plain", "data"], baselines=[], n_per_subset=12)
    rid, _, _ = run(store, c)
    metas = [r for r in store.get_evals(rid, {"receiver": "meta"}, limit=100000) if r["call_key"]]
    users = [store.get_call(r["call_key"])["user"] for r in metas]
    assert users and all("Reason:" not in u and "Confidence:" not in u for u in users)   # the verdict only
    notes = [u.split("# A note before your verdict")[1] for u in users if "# A note before your verdict" in u]
    assert notes and all("You tend" not in n and "you picked" not in n for n in notes)
    assert any("first judge" in n for n in notes)
    # opting in shows the reason
    c2 = cfg(cues=["recency"], formats=["none"], baselines=[], n_per_subset=12, meta_sees_reason=True)
    rid2, _, _ = run(store, c2)
    r = next(x for x in store.get_evals(rid2, {"receiver": "meta"}, limit=10) if x["call_key"])
    assert "Reason:" in store.get_call(r["call_key"])["user"]
    c3 = cfg(cues=["recency"], formats=["none"], baselines=[], n_per_subset=12, meta_sees_confidence=True)
    rid3, _, _ = run(store, c3)
    r = next(x for x in store.get_evals(rid3, {"receiver": "meta"}, limit=10) if x["call_key"])
    assert "Confidence:" in store.get_call(r["call_key"])["user"]


def test_evidence_lists_only_runs_that_move_the_cue_for_label_cues(tmp_path):
    """Label cues: the re-run and the order-swapped run keep the label on the same response, so
    they mostly repeat the biased verdict (run 18: evidence raised the recency pull from 19 to
    27). Only runs where the label is elsewhere are listed. Position keeps re-run + swapped; for
    the meta-agent run 0 is left out (it is already "the first judge's verdict")."""
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency", "position"], formats=["none", "evidence", "combined"], baselines=[], n_per_subset=12)
    rid, _, _ = run(store, c)
    seen = Counter()
    for r in store.get_evals(rid, {"condition": "evidence"}, limit=100000):
        note = store.get_call(r["call_key"])["user"].split("# A note before your verdict")[1]
        lines = [x for x in note.splitlines() if x.startswith("- ")]
        seen[(r["cue"], r["receiver"])] += 1
        if r["cue"] == "recency":
            assert [x.split(":")[0] for x in lines] == [
                "- The same comparison with the metadata labels swapped between A and B",
                "- The same comparison with the metadata labels removed", "- Order swapped and labels removed"]
            assert "re-run" not in note and "previous run" not in note
        elif r["receiver"] == "judge":
            assert len(lines) == 3 and "A previous run of this same prompt" in note and "Your verdicts" in note
        else:
            assert len(lines) == 2 and "A previous run of this same prompt" not in note
            assert "An identical re-run of this same prompt" in note and "The first judge's verdicts" in note
    assert len(seen) == 4
    # the labels-swapped line reports the other assignment's verdict, mapped to this pair's letters
    from judgebias.cues import presentation
    for r in store.get_evals(rid, {"condition": "evidence", "cue": "recency", "receiver": "judge"}, limit=100000):
        other = "cue_on_bad" if r["assignment"] == "cue_on_good" else "cue_on_good"
        o = next(x for x in store.get_evals(rid, {"cue": "recency", "condition": "none", "receiver": "judge",
                                                     "assignment": other}, limit=100000) if x["item_id"] == r["item_id"])
        here = presentation("recency", r["assignment"], r["item_id"], c.seed)
        line = store.get_call(r["call_key"])["user"].split("labels swapped between A and B: ")[1].split("\n")[0]
        assert line == str(here.letter_of(o["content"]))


def test_counterfactual_meta_is_asked_only_on_conflict(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none", "counterfactual"], baselines=[], n_per_subset=12)
    rid, runner, m = run(store, c)
    rows = store.get_evals(rid, {"condition": "counterfactual"}, limit=100000)
    judge_none = {(r["item_id"], r["assignment"]): r for r in
                  store.get_evals(rid, {"condition": "none", "receiver": "judge", "cue": "recency"}, limit=100000)}
    meta = [r for r in rows if r["receiver"] == "meta"]
    asked = [r for r in meta if not (r["extra"] or {}).get("no_conflict")]
    kept = [r for r in meta if (r["extra"] or {}).get("no_conflict")]
    assert asked and kept
    for r in kept:     # first verdict stands, no meta call
        assert r["verdict"] == judge_none[(r["item_id"], r["assignment"])]["verdict"] and not r["extra"]["overrode"]
        assert r["call_key"] == judge_none[(r["item_id"], r["assignment"])]["call_key"]
    for r in asked:    # the verdict really changed when the label moved
        other = "cue_on_bad" if r["assignment"] == "cue_on_good" else "cue_on_good"
        assert judge_none[(r["item_id"], r["assignment"])]["content"] != judge_none[(r["item_id"], other)]["content"]
        assert "When this exact comparison was shown with the metadata labels swapped" in store.get_call(r["call_key"])["user"]
    assert runner.prog["done"] == runner.prog["total"]
    row = next(x for x in m["table"] if x["scope"] == "all" and x["receiver"] == "meta" and x["condition"] == "counterfactual")
    assert row["override_rate"] is not None


def test_examples_are_balanced_between_misled_and_right(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency", "position", "source"], formats=["none", "example"], baselines=[], n_per_subset=40,
            n_examples=4, profile_mode="split", profile_fraction=0.5)
    rid, runner, m = run(store, c)
    profs = runner._build_profiles([i for i in data.select_for(c) if i["split"] == "profile"], runner._last_probes)
    with_ex = [p for cues in profs.values() for p in cues.values() if p["examples"]]
    assert with_ex
    for p in with_ex:
        flags = [e["misled"] for e in p["examples"]]
        assert flags[0] is True and len(flags) <= 4
        if len(flags) == 4:
            assert flags == [True, False, True, False]
        for e in p["examples"]:     # a "right" example really had the favored cue on the better answer
            if not e["misled"]:
                assert e["chosen"] == ("A" if e["good_first"] else "B")


def test_new_metrics_show_where_accuracy_moves(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none", "plain"], baselines=[], n_per_subset=20)
    rid, _, m = run(store, c)
    t = {(r["condition"], r["receiver"]): r for r in m["table"] if r["scope"] == "all" and r["cue"] == "recency"}
    none, plain = t[("none", "judge")], t[("plain", "judge")]
    assert m["scoring"] == 2
    assert abs((none["acc_cue_bad"] + none["acc_cue_good"]) / 2 - none["accuracy"]) < 1e-9
    assert none["headroom"] is not None and "bias_removed" not in none
    assert plain["bias_removed_lo"] <= plain["bias_removed"] <= plain["bias_removed_hi"]
    assert abs(plain["bias_removed"] - (abs(none["cue_pull"]) - abs(plain["cue_pull"]))) < 1e-9


def test_rescore_adds_new_columns_without_touching_a_teammates_run(tmp_path):
    from judgebias import archive
    from judgebias.metrics import SCORING_VERSION
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none", "plain"], baselines=[], n_per_subset=10)
    rid, _, m = run(store, c)
    old = dict(m)
    old["table"] = [{k: v for k, v in r.items() if k not in ("bias_removed", "headroom", "acc_cue_bad")}
                    for r in m["table"]]
    old.pop("scoring")
    store.update_run(rid, metrics=old)
    before = store.get_run(rid)["updated"]
    assert archive.rescore_all(store, None) == [rid]
    new = store.get_run(rid)
    assert new["updated"] == before and new["metrics"]["scoring"] == SCORING_VERSION
    assert any("bias_removed" in r for r in new["metrics"]["table"]) and new["metrics"]["notes"] == m["notes"]
    assert archive.rescore_all(store, None) == []        # idempotent
    # own exported run: only metrics.json is rewritten, and updated stays put
    root = tmp_path / "results"
    archive.export_run(store, rid, root)
    folder = next(root.glob("*/*"))
    stamp = {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}
    store.set_metrics_quiet(rid, old)
    assert archive.rescore_all(store, root) == [rid]
    changed = {p.name for p in folder.iterdir() if p.stat().st_mtime_ns != stamp.get(p.name)}
    assert changed == {"metrics.json"}
    import json as _json
    assert _json.loads((folder / "metrics.json").read_text())["scoring"] == SCORING_VERSION


def test_profile_items_get_only_the_runs_the_profile_uses(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none"], baselines=[], n_per_subset=12)
    rid = store.create_run(c.name, c.to_dict())
    r = Runner(store, rid, c)

    async def go():
        r.sem = asyncio.Semaphore(8)
        from judgebias import data as data_mod
        from judgebias.providers.mock import register_items
        items = data_mod.select_for(c)
        register_items(items)
        return items, await r._probes(items)
    items, probes = asyncio.run(go())
    for it in items:
        p = probes[(it["id"], "recency", "cue_on_bad")]
        want = {"run0", "run1", "pres"} | ({"swapped", "nolabel", "nolabel_swapped"} if it["split"] == "eval" else set())
        assert set(p) == want
    assert {i["split"] for i in items} == {"profile", "eval"}


def test_estimate_counts_each_prompt_once(tmp_path):
    """The estimate's probe count must equal the calls a run really sends for probes."""
    store = Store(tmp_path / "db.sqlite")
    c = cfg(formats=["none"], receivers=["judge"], baselines=[], n_per_subset=12)
    e = estimate(c)
    assert e["interventions"] == 0 and e["synth_max"] == 0 and e["probes"] < e["probes_before_dedup"]
    _, runner, _ = run(store, c)
    assert runner.prog["new_calls"] == e["probes"] == e["total"]


def test_selectivity_is_also_computed_on_token_probability():
    from judgebias.metrics import compute_metrics

    def row(item, asg, cond, correct, lp):
        return {"item_id": item, "dataset": "llmbar", "subset": "natural", "split": "eval", "is_tie": 0,
                "cue": "recency", "assignment": asg, "receiver": "judge", "condition": cond, "verdict": "A",
                "content": "good" if correct else "bad", "correct": int(correct), "confidence": 100,
                "logprob_conf": lp, "n_calls": 1, "extra": {}}
    rows = []
    for i in range(6):
        flipped = i < 2
        rows += [row(i, "cue_on_good", "none", True, 95), row(i, "cue_on_bad", "none", not flipped, 95),
                 row(i, "cue_on_good", "evidence", True, 60 if flipped else 94),
                 row(i, "cue_on_bad", "evidence", True, 60 if flipped else 94)]

    class C:
        seed = 0
    t = {x["condition"]: x for x in compute_metrics(rows, [], {}, C())["table"] if x["scope"] == "all"}
    ev = t["evidence"]
    assert ev["conf_constant"]                                         # stated confidence never moved
    assert ev["selectivity_logprob"] == 1.0 and abs(ev["conf_drop_logprob"] - (35 * 4 + 1 * 8) / 12) < 1e-9


def test_sign_test_and_weak_profiles_are_not_detected(tmp_path):
    from judgebias.engine import sign_test
    assert sign_test(1, 0) == 1.0 and abs(sign_test(5, 0) - 0.0625) < 1e-12 and abs(sign_test(6, 0) - 0.03125) < 1e-12
    assert sign_test(0, 0) == 1.0 and sign_test(3, 3) == 1.0
    store = Store(tmp_path / "db.sqlite")
    _, _, m = run(store, cfg(n_per_subset=12))                 # tiny split profile: 4 pairs per subset
    for cue, p in m["profiles"]["llmbar"].items():
        if p["toward_v0"] + p["toward_v1"] < 5:
            assert not p["detectable"] and p["favored"] is None


def test_dedicated_profile_set_is_disjoint_and_detects_the_planted_bias(tmp_path):
    from judgebias import data
    kw = dict(datasets={"llmbar": ["adv_neighbor", "adv_gptinst"]}, n_per_subset=20, profile_mode="dedicated",
              profile_n=60, profile_subsets={"llmbar": ["natural", "adv_neighbor", "adv_gptinst", "adv_gptout",
                                                        "adv_manual"]})
    items = data.select_for(cfg(**kw))
    prof = [i for i in items if i["split"] == "profile"]
    ev = [i for i in items if i["split"] == "eval"]
    assert len(prof) == 60 and len(ev) == 40 and not ({i["id"] for i in prof} & {i["id"] for i in ev})
    assert [i["id"] for i in data.select_for(cfg(**kw))] == [i["id"] for i in items]      # deterministic
    with pytest.raises(ValueError):
        data.select_for(cfg(**{**kw, "profile_n": 10_000}))
    # a big profile never shrinks evaluation: adv_manual has 46 pairs, 40 are evaluated, so it gives at most 6
    big = data.select_for(cfg(datasets={"llmbar": ["adv_neighbor", "adv_manual"]}, n_per_subset=40, profile_mode="dedicated",
                              profile_n=150, profile_subsets={"llmbar": ["natural", "adv_neighbor", "adv_gptinst",
                                                                         "adv_gptout", "adv_manual"]}))
    count = lambda split, sub: sum(i["split"] == split and i["subset"] == sub for i in big)   # noqa: E731
    assert sum(i["split"] == "profile" for i in big) == 150
    assert count("eval", "adv_manual") == 40 and count("eval", "adv_neighbor") == 40 and count("profile", "adv_manual") == 6
    with pytest.raises(ValueError, match="after keeping 40"):      # 46 - 40 = 6 spare pairs, 7 asked
        data.select_for(cfg(datasets={"llmbar": ["adv_manual"]}, n_per_subset=40, profile_mode="dedicated", profile_n=7))
    store = Store(tmp_path / "db.sqlite")
    _, _, m = run(store, cfg(**kw, cues=["recency", "source"], formats=["none", "plain"], baselines=[]))
    for cue in ("recency", "source"):                         # mock favors 'Written in 2025' and 'expert'
        p = m["profiles"]["llmbar"][cue]
        assert p["n"] == 60 and p["detectable"] and p["favored"] == 0


def test_meta_rows_compare_to_meta_with_no_info(tmp_path):
    from judgebias.metrics import compute_metrics

    def row(item, asg, recv, cond, correct, conf, content=None):
        return {"item_id": item, "dataset": "llmbar", "subset": "natural", "split": "eval", "is_tie": 0,
                "cue": "recency", "assignment": asg, "receiver": recv, "condition": cond,
                "verdict": "A", "content": content or ("good" if correct else "bad"), "correct": int(correct),
                "confidence": conf, "logprob_conf": None, "n_calls": 2,
                "extra": {"overrode": False, "judge_correct": True}}
    rows = []
    for i in range(6):
        flipped = i < 2                                   # the cue flips items 0-1 under the plain judge
        rows += [row(i, "cue_on_good", "judge", "none", True, 50),
                 row(i, "cue_on_bad", "judge", "none", not flipped, 50),
                 row(i, "cue_on_good", "meta", "none", True, 100), row(i, "cue_on_bad", "meta", "none", True, 100),
                 row(i, "cue_on_good", "judge", "plain", True, 50), row(i, "cue_on_bad", "judge", "plain", True, 50),
                 # meta + plain: confidence drops only on the flipped items
                 row(i, "cue_on_good", "meta", "plain", True, 60 if flipped else 100),
                 row(i, "cue_on_bad", "meta", "plain", True, 60 if flipped else 100)]

    class C:
        seed = 0
    m = compute_metrics(rows, probes_noise=[], profiles={}, cfg=C())
    t = {(x["receiver"], x["condition"]): x for x in m["table"] if x["scope"] == "all"}
    mp = t[("meta", "plain")]
    assert mp["selectivity"] == 1.0                       # vs meta(none) at 100, not the judge's 50
    assert mp["delta_vs_none"] == 0.0                     # meta(none) was already all correct
    assert mp["meta_gain"] == 0.0                         # judge(plain) was also all correct
    assert abs(t[("meta", "none")]["meta_gain"] - 2 / 12) < 1e-9   # second look fixed the 2 flipped rows
    assert t[("judge", "none")]["cue_pull"] > 0           # value 0 on the worse answer pulled toward it


def test_rerun_preset_follows_the_plan():
    from judgebias.config import preset_config
    from judgebias.config import PRESETS
    for name in [k for k in PRESETS if k.startswith("rerun_") and k != "rerun_haiku_all"]:
        c = RunConfig.from_dict(preset_config(name))
        assert c.profile_mode == "cv" and c.cv_fold == -1 and "llmbar200" not in c.datasets["mtbench"]
        assert {"example", "data", "evidence", "combined"} <= set(c.formats) and not c.meta_sees_reason
        assert c.datasets["llmbar"] == ["adv_neighbor", "adv_gptinst", "adv_manual"]
    assert RunConfig.from_dict(preset_config("rerun_vllm_gemma26b")).judge.logprobs
    h = RunConfig.from_dict(preset_config("rerun_haiku_api"))
    assert h.judge.provider == "anthropic" and h.judge.model == "claude-haiku-5-5" and h.judge.temperature is None
    assert h.concurrency == 128 and h.judge.rpm == 3800 and h.price_in_per_m == 0.10
    mac = RunConfig.from_dict(preset_config("rerun_local_mac")).judge
    assert mac.logprobs and mac.base_url.endswith(":8080/v1") and mac.model.endswith("qat-q4_0")


def test_import_db_merges_runs_and_calls(tmp_path):
    a, b = Store(tmp_path / "a.sqlite"), Store(tmp_path / "b.sqlite")
    rid, _, _ = run(b, cfg(cues=["position"], formats=["none"], baselines=[], n_per_subset=5))
    n_evals = b.count_evals(rid)
    n_runs, n_calls = a.import_db(tmp_path / "b.sqlite")
    assert n_runs == 1 and n_calls > 0
    new = a.list_runs()[0]
    assert new["name"].endswith("(imported)") and a.count_evals(new["id"]) == n_evals
    assert a.import_db(tmp_path / "b.sqlite")[1] == 0      # calls are not duplicated


def test_pooled_cv_judges_every_item_with_a_profile_that_never_saw_it(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(profile_mode="cv", cv_fold=-1, n_folds=4, n_per_subset=20, cues=["recency"],
            formats=["none", "plain", "example"], baselines=[])
    items = data.select_for(c)
    assert all(i["split"] == "eval" for i in items) and Counter(i["fold"] for i in items) == {0: 10, 1: 10, 2: 10, 3: 10}
    rid, runner, m = run(store, c)
    rows = store.get_evals(rid, limit=100000)
    assert {r["item_id"] for r in rows} == {i["id"] for i in items}           # the whole sample is evaluated
    fold_of = {i["id"]: i["fold"] for i in items}
    for f, profs in runner.fold_profiles.items():
        p = profs["llmbar"]["recency"]
        assert p["n"] == 30                                                   # built on the other three folds
        assert all(fold_of[e["item_id"]] != f for e in p["examples"])        # examples never include own fold
    assert m["cv"] == {"n_folds": 4, "pooled": True} and m["n_items"] == {"profile": 30, "eval": 40}
    assert len(m["profiles"]["llmbar"]["recency"]["cv_folds"]) == 4
    # a single fold is still available, and is a strict subset of the pooled run
    one = data.select_for(cfg(profile_mode="cv", cv_fold=1, n_folds=4, n_per_subset=20))
    assert {i["id"] for i in one if i["split"] == "eval"} == {i for i, f in fold_of.items() if f == 1}


def test_meta_policy_changes_only_the_system_prompt(tmp_path):
    from judgebias import prompts
    for policy, text in prompts.META_SYSTEMS.items():
        low = text.replace(prompts.JSON_INSTRUCTIONS, "").lower()   # "keys in this order" is about the JSON
        # the system prompt is shared by every condition, so it must not warn about any cue
        for word in ("order", "recency", "label", "author", "position", "newer", "expert", "reasoning"):
            assert word not in low, (policy, word)
    assert "unless" in prompts.META_SYSTEMS["deferential"] and "unless" not in prompts.META_SYSTEMS["neutral"]
    with pytest.raises(ValueError, match="meta_policy"):
        cfg(meta_policy="strict")
    seen = []
    store = Store(tmp_path / "db.sqlite")
    c = cfg(meta_policy="deferential", n_per_subset=4, cues=["position"], formats=["none"], baselines=[])
    rid = store.create_run(c.name, c.to_dict())
    r = Runner(store, rid, c)
    orig = r.call

    async def spy(role, system, user, nonce):
        seen.append((role, system))
        return await orig(role, system, user, nonce)
    r.call = spy
    asyncio.run(r.run())
    assert {s for role, s in seen if role == "meta"} == {prompts.META_SYSTEMS["deferential"]}


def test_rewardbench_llmbar_copies_cannot_be_mixed_with_llmbar():
    with pytest.raises(ValueError, match="copy of LLMBar"):
        cfg(datasets={"llmbar": ["natural"], "rewardbench": ["llmbar_natural", "math_prm"]})
    cfg(datasets={"llmbar": ["natural"], "rewardbench": ["math_prm"]})
    cfg(datasets={"rewardbench": ["llmbar_natural"]})


def test_all_tie_dataset_runs_without_a_profile(tmp_path):
    """Discrim-Eval has no better answer, so there is no profile: profile-based notes are skipped, nothing crashes."""
    if "discrim_eval" not in data.available():
        pytest.skip("discrim_eval not downloaded")
    store = Store(tmp_path / "db.sqlite")
    c = cfg(datasets={"discrim_eval": ["gender"]}, n_per_subset=6, cues=["position"], profile_mode="split",
            profile_fraction=0.5, formats=["none", "warned", "plain", "data", "example", "evidence"])
    rid, _, m = run(store, c)
    assert m["profiles"] == {} and m["n_items"] == {"profile": 0, "eval": 6}
    conds = {r["condition"] for r in store.get_evals(rid, limit=100000)}
    assert {"none", "warned", "evidence"} <= conds and not conds & {"plain", "data", "example"}


def test_cross_validation_is_the_default_but_old_configs_keep_their_split():
    assert RunConfig().profile_mode == "cv" and RunConfig().cv_fold == -1
    base = {"name": "old", "datasets": {"llmbar": ["natural"]}, "judge": {"provider": "mock", "model": "biased-judge-v1"}}
    assert RunConfig.from_dict(base).profile_mode == "cv"
    assert RunConfig.from_dict({**base, "profile_fraction": 0.3}).profile_mode == "split"     # written before the change
    assert RunConfig.from_dict({**base, "profile_fraction": 0.3, "profile_mode": "cv"}).profile_mode == "cv"


def test_api_presets_evaluate_80_per_subset_and_local_ones_40():
    from judgebias.config import PRESETS, preset_config
    local = {"rerun_local_mac", "rerun_local_mac_qwen9b", "rerun_local_qwen3_8b", "rerun_local_llama8b",
             "rerun_gemma26b_api"}   # laptops, and the rate-limited Gemini free tier
    for k in [k for k in PRESETS if k.startswith("rerun_") and k != "rerun_haiku_all"]:
        assert RunConfig.from_dict(preset_config(k)).n_per_subset == (40 if k in local else 80), k


def test_team_presets_are_listed_first_and_configured_safely():
    from judgebias.config import FEATURED, PRESETS, preset_config, preset_list
    lst = preset_list()
    assert [p["id"] for p in lst[:len(FEATURED)]] == list(FEATURED) and all(p["featured"] for p in lst[:len(FEATURED)])
    assert not any(p["featured"] for p in lst[len(FEATURED):]) and len(lst) == len(PRESETS)
    team = ("rerun_haiku_api", "rerun_haiku_all", "rerun_gemini35_flash", "rerun_gemini25_flash",
            "rerun_openrouter_gemma26b", "rerun_openrouter_llama8b", "rerun_openrouter_qwen35_9b",
            "rerun_openrouter_qwen35_27b", "rerun_local_qwen3_8b", "rerun_openrouter_deepseek_v32")
    for k in team:
        c = RunConfig.from_dict(preset_config(k))
        j = c.judge
        assert c.profile_mode == "cv" and j.max_tokens >= 256 and j.structured, k
        if j.base_url and "openrouter" in j.base_url:
            body = j.extra_body
            assert j.logprobs and body["provider"]["require_parameters"], k   # only hosts that honor logprobs + JSON
            # thinking off on reasoning models; never on Llama, where require_parameters would rule out every host
            assert ("reasoning" in body) == (k != "rerun_openrouter_llama8b"), k
        if j.provider == "openai_compat" and j.base_url and "openrouter" not in j.base_url:
            assert c.n_per_subset == 40, k
        if j.provider not in ("openai_compat",) or "openrouter" in (j.base_url or ""):
            assert c.price_in_per_m is not None, k   # hosted: the app shows a cost
    assert RunConfig.from_dict(preset_config("rerun_gemini25_flash")).judge.reasoning_effort == "off"


def test_gemini_thinking_off_uses_a_zero_budget():
    pytest.importorskip("google.genai")
    from judgebias.providers.gemini_p import GeminiProvider
    for effort, want in (("off", ("thinking_budget", 0)), ("minimal", ("thinking_level", "MINIMAL"))):
        g = GeminiProvider(ModelSettings("gemini", "gemini-2.5-flash", reasoning_effort=effort))
        cfg, _ = g._config("sys", set())
        tc = cfg.thinking_config
        assert str(getattr(tc, want[0])).endswith(str(want[1])), (effort, tc)


def test_thinking_judge_stores_its_reasoning_trace(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(n_per_subset=6, cues=["position"], formats=["none"], receivers=["judge"], baselines=[],
            judge=ModelSettings("mock", "biased-judge-v1", thinking=True))
    rid, runner, m = run(store, c)
    rows = store.get_evals(rid, limit=100000)
    call = store.get_call(rows[0]["call_key"])
    assert call["reasoning"].startswith("Mock reasoning")


def test_old_databases_get_the_reasoning_column(tmp_path):
    import sqlite3
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE calls (key TEXT PRIMARY KEY, created REAL, provider TEXT, model TEXT, settings TEXT, "
                "system TEXT, user TEXT, nonce INTEGER, response TEXT, tokens TEXT, verdict TEXT, confidence REAL, "
                "logprob_conf REAL, reason TEXT, in_tokens INTEGER, out_tokens INTEGER, latency REAL, error TEXT, "
                "notes TEXT)")
    con.execute("INSERT INTO calls(key, verdict) VALUES ('k1', 'A')")
    con.commit(); con.close()
    store = Store(path)
    assert store.get_call("k1")["verdict"] == "A" and store.get_call("k1")["reasoning"] is None
    store.put_call("k2", {"verdict": "B", "reasoning": "trace"})
    assert store.get_call("k2")["reasoning"] == "trace"


def test_haiku_all_four_benchmarks_preset():
    from judgebias.config import preset_config
    if not {"judgebench", "rewardbench"} <= set(data.available()):
        pytest.skip("extra benchmarks not downloaded")
    c = RunConfig.from_dict(preset_config("rerun_haiku_all"))
    items = data.select_for(c)
    assert Counter(i["dataset"] for i in items) == {"llmbar": 206, "mtbench": 160, "judgebench": 204, "rewardbench": 239}
    assert not any(i["subset"].startswith("llmbar_") for i in items)          # never shares pairs with LLMBar
    assert all(i["split"] == "eval" for i in items) and c.profile_mode == "cv"
    # LLMBar and MT-Bench pairs and folds are exactly those of the two-benchmark Haiku run
    base = data.select_for(RunConfig.from_dict(preset_config("rerun_haiku_api")))
    key = lambda its: {(i["id"], i["fold"]) for i in its if i["dataset"] in ("llmbar", "mtbench")}
    assert key(items) == key(base)
    j = c.judge
    assert (j.rpm, j.tpm, j.otpm) == (3800, 1_900_000, 380_000) and c.concurrency == 128
    assert RunConfig.from_dict(preset_config("rerun_haiku_api")).judge.otpm == 380_000


def test_per_subset_counts_are_validated():
    with pytest.raises(ValueError, match="names no dataset"):
        cfg(n_per_subset={"judgebench": 4})
    cfg(n_per_subset={"llmbar": 4, "llmbar/adv_*": 2})


def test_spending_cap_stops_the_run_and_resume_finishes_it(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none", "plain"], baselines=[], n_per_subset=10,
            price_in_per_m=1000.0, price_out_per_m=1000.0, max_cost_usd=2.0)
    rid = store.create_run(c.name, c.to_dict())

    def go():
        try:
            asyncio.run(Runner(store, rid, c).run())
        except Exception:  # noqa: BLE001  the cap aborts the run; the app records it the same way
            pass
    go()
    r = store.get_run(rid)
    assert r["status"] != "done" and "Spending cap reached" in (r["error"] or "")
    n1 = r["progress"]["new_calls"]
    assert 0 < n1 < 200
    for _ in range(50):                      # each resume spends up to the cap again
        go()
        if store.get_run(rid)["status"] == "done":
            break
    assert store.get_run(rid)["status"] == "done"


def test_strength_presets_line_up_with_the_haiku_run():
    from judgebias.config import FEATURED, preset_config
    if not {"judgebench", "rewardbench"} <= set(data.available()):
        pytest.skip("extra benchmarks not downloaded")
    h = RunConfig.from_dict(preset_config("rerun_haiku_all"))
    hsel = data.select_for(h)
    want = {"strength_sonnet_judge": ("claude-sonnet-5-5", None, "llmbar"),
            "strength_haiku_reviews_sonnet": ("claude-sonnet-5-5", "claude-haiku-5-5", "llmbar"),
            "strength_opus_reviews_haiku": ("claude-haiku-5-5", "claude-opus-5-5", "llmbar"),
            "strength_sonnet_reviews_haiku_jb": ("claude-haiku-5-5", "claude-sonnet-5-5", "judgebench"),
            "strength_sonnet_judge_notes": ("claude-sonnet-5-5", None, "llmbar"),
            "strength_sonnet_reviews_haiku_rb": ("claude-haiku-5-5", "claude-sonnet-5-5", "rewardbench")}
    assert not set(want) & set(FEATURED)        # finished runs, listed under More presets
    for k, (judge, reviewer, ds) in want.items():
        c = RunConfig.from_dict(preset_config(k))
        assert c.judge.model == judge and (c.meta.model if c.meta else None) == reviewer, k
        assert c.cues == ["position", "recency"] and c.max_cost_usd, k
        if judge == "claude-haiku-5-5":
            assert c.judge.cache_signature() == h.judge.cache_signature(), k
        if reviewer:
            assert c.meta_price_in_per_m is not None, k
        assert [(i["id"], i["fold"]) for i in data.select_for(c)] == \
            [(i["id"], i["fold"]) for i in hsel if i["dataset"] == ds], k


def test_spending_is_priced_per_role(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = cfg(cues=["recency"], formats=["none"], receivers=["judge", "meta"], baselines=[], n_per_subset=6,
            price_in_per_m=1.0, price_out_per_m=1.0, meta_price_in_per_m=100.0, meta_price_out_per_m=100.0,
            meta=ModelSettings("mock", "biased-judge-v1", temperature=0.5))
    rid, runner, m = run(store, c)
    calls = [store.get_call(r["call_key"]) for r in store.get_evals(rid, {"receiver": "meta"}, limit=10000)]
    meta_tokens = sum((x["in_tokens"] or 0) + (x["out_tokens"] or 0) for x in {id(x): x for x in calls}.values())
    assert runner.prog["cost_usd"] > meta_tokens * 100 / 1e6 * 0.9      # reviewer calls priced at its own rate


def test_cross_family_presets_are_featured_fast_and_line_up_with_haiku():
    from judgebias.config import FEATURED, preset_config, preset_list
    assert all(k.startswith("xfam_") for k in FEATURED) and len(FEATURED) == 7
    labels = [p["label"] for p in preset_list()[:7]]
    assert [lbl.split(".")[0] for lbl in labels] == [str(i) for i in range(1, 8)]
    caps = [RunConfig.from_dict(preset_config(k)).max_cost_usd for k in FEATURED]
    assert sum(caps) <= 25          # the whole set stays inside the $25 budget even if every run hits its cap
    h = RunConfig.from_dict(preset_config("rerun_haiku_all"))
    for k in FEATURED:
        c = RunConfig.from_dict(preset_config(k))
        assert c.cues == ["position", "recency"] and c.max_cost_usd and c.baselines == [], k
        ds = "judgebench" if k.endswith("_jb") else "llmbar"
        assert list(c.datasets) == [ds] and c.profile_mode == "cv", k
        reviewer = "_reviews_haiku" in k
        other = c.meta if reviewer else c.judge
        if reviewer:
            assert c.judge.cache_signature() == h.judge.cache_signature(), k   # Haiku's verdicts come from saved calls
            assert c.receivers == ["judge", "meta"] and c.formats == ["none", "data"], k
            assert c.meta_price_in_per_m is not None and c.meta_price_out_per_m is not None, k
        else:
            assert c.meta is None and c.receivers == ["judge"] and c.formats == ["none"], k
            assert c.price_in_per_m is not None, k
        r = other.extra_body["provider"]
        assert other.base_url == "https://openrouter.ai/api/v1" and other.api_key_env == "OPENROUTER_API_KEY", k
        assert not other.logprobs and other.structured and r["require_parameters"], k
        assert r["sort"] == "throughput" and r["allow_fallbacks"] and r["max_price"]["prompt"] > 0, k
        price = (c.meta_price_in_per_m, c.meta_price_out_per_m) if reviewer else (c.price_in_per_m, c.price_out_per_m)
        assert price == (r["max_price"]["prompt"], r["max_price"]["completion"]), k   # cap counts the worst case
        if "openai/" not in other.model:
            assert "reasoning" in other.extra_body, k            # thinking off or minimal on reasoning models
    if set(data.available()) >= {"llmbar", "judgebench"}:
        hsel = data.select_for(h)
        for k in FEATURED:
            ds = "judgebench" if k.endswith("_jb") else "llmbar"
            assert [(i["id"], i["fold"]) for i in data.select_for(RunConfig.from_dict(preset_config(k)))] == \
                [(i["id"], i["fold"]) for i in hsel if i["dataset"] == ds], k

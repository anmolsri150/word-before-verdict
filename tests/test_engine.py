import asyncio
import threading
from collections import Counter

import pytest

from judgebias.config import RunConfig
from judgebias.engine import RunAborted, RunCancelled, Runner, estimate
from judgebias.providers import LLMResponse, ModelSettings
from judgebias.store import Store


def cfg(**kw):
    base = dict(name="t", datasets={"llmbar": ["natural", "adv_neighbor"]}, n_per_subset=12,
                judge=ModelSettings("mock", "biased-judge-v1"), concurrency=8)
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
            assert per[(cue, "meta", f)] == 2 * n_eval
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
    assert w["delta_lo"] <= w["delta_vs_plain"] <= w["delta_hi"]
    assert abs(w["delta_vs_plain"] - (w["accuracy"] - t[("all", "recency", "judge", "none")]["accuracy"])) < 1e-9
    assert ("all", "recency", "judge", "blind") in t


def test_presets_validate_and_are_small():
    from judgebias.config import PRESETS, preset_config
    for name in PRESETS:
        c = RunConfig.from_dict(preset_config(name))
        if c.judge.provider != "mock":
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

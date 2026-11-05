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
            assert per[(cue, "judge", b)] == 2 * n_eval
    assert per[("nocue", "judge", "none")] == n_eval
    assert all(r["split"] == "eval" for r in rows)
    # every metrics row has an accuracy in [0, 1]
    assert all(0 <= t["accuracy"] <= 1 for t in m["table"])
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

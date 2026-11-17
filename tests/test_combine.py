"""Combining single-dataset runs into one run per model."""
import asyncio

from fastapi.testclient import TestClient

from judgebias import archive, browse, combine
from judgebias.config import RunConfig
from judgebias.engine import Runner
from judgebias.providers import ModelSettings
from judgebias.store import Store

N = 10


def cfg_for(datasets, name, **judge):
    c = RunConfig(name=name, datasets=datasets, n_per_subset=N, cues=["position", "recency"],
                  formats=["none", "plain", "evidence"], baselines=["swap_tie", "majority"],
                  judge=ModelSettings("mock", "biased-judge-v1", **judge))
    c.validate()
    return c


def run(store, datasets, name, **judge):
    c = cfg_for(datasets, name, **judge)
    rid = store.create_run(c.name, c.to_dict())
    asyncio.run(Runner(store, rid, c).run())
    return rid


def eval_set(store, rid):
    cols = ("dataset", "item_id", "cue", "assignment", "receiver", "condition", "verdict", "content", "correct",
            "call_key")
    return sorted(tuple(e[k] for k in cols) for e in store.get_evals(rid, limit=10**6))


def test_combined_run_equals_a_native_multi_dataset_run(tmp_path):
    st = Store(tmp_path / "c.sqlite")
    a = run(st, {"llmbar": ["natural"]}, "sweep_mock_llmbar_cv")
    b = run(st, {"mtbench": ["clear", "tie"]}, "sweep_mock_mtbench_cv (imported)")
    before = {r: (st.get_run(r)["metrics"], st.count_evals(r)) for r in (a, b)}
    native = run(st, {"llmbar": ["natural"], "mtbench": ["clear", "tie"]}, "both at once")

    out = combine.combine(st)
    assert [(g["action"], g["name"], g["sources"]) for g in out] == \
        [("create", "sweep_mock_combined_cv", [("llmbar", a), ("mtbench", b)])]
    rid = out[0]["run_id"]
    got, ref = st.get_run(rid), st.get_run(native)
    assert got["status"] == "done" and got["config"]["datasets"] == ref["config"]["datasets"]
    assert got["metrics"]["table"] == ref["metrics"]["table"]
    assert got["metrics"]["profiles"] == ref["metrics"]["profiles"]
    assert eval_set(st, rid) == eval_set(st, native)
    assert got["progress"]["done"] == sum(st.get_run(r)["progress"]["done"] for r in (a, b))
    assert "llmbar #" in got["metrics"]["notes"][0]
    assert {r: (st.get_run(r)["metrics"], st.count_evals(r)) for r in (a, b)} == before   # sources untouched
    # the item browser rebuilds the same items and finds every probe the source runs sent
    items = browse.item_list(st, got)["items"]
    assert len(items) == len(browse.item_list(st, ref)["items"]) and all(
        v["found"] for it in items for v in it["plain"].values())


def test_rerunning_refreshes_in_place_and_reports_missing_datasets(tmp_path):
    st = Store(tmp_path / "c.sqlite")
    a = run(st, {"llmbar": ["natural"]}, "s_mock_llmbar")
    b = run(st, {"mtbench": ["clear"]}, "s_mock_mtbench")
    # another dataset of the same sweep that has not finished: reported, not combined
    pending = st.create_run("s_mock_judgebench", cfg_for({"judgebench": ["livebench_math"]}, "x").to_dict())
    st.update_run(pending, status="interrupted")
    first = combine.combine(st)
    assert first[0]["action"] == "create" and first[0]["missing"] == ["judgebench"]
    rid = first[0]["run_id"]
    assert combine.combine(st)[0]["action"] == "unchanged" and combine.combine(st, dry_run=True)[0]["run_id"] == rid

    # it finishes later, on another server (different base_url): same run id, now three datasets
    c = run(st, {"judgebench": ["livebench_math"]}, "s_mock_judgebench", base_url="http://other:8000/v1")
    again = combine.combine(st)
    assert len(again) == 1 and again[0]["action"] == "update" and again[0]["run_id"] == rid
    assert again[0]["missing"] == [] and [s for s, _ in again[0]["sources"]] == ["judgebench", "llmbar", "mtbench"]
    got = st.get_run(rid)
    assert st.count_evals(rid) == sum(st.count_evals(r) for r in (a, b, c))
    assert sorted({r["dataset"] for r in got["metrics"]["table"]}) == ["judgebench", "llmbar", "mtbench"]
    assert list(got["config"]["combined"]["judges"]) == ["judgebench"]
    items = browse.item_list(st, got)["items"]          # probes of the judgebench run are still found
    assert all(v["found"] for it in items if it["dataset"] == "judgebench" for v in it["plain"].values())


def test_different_models_are_not_combined_and_combined_runs_are_views(tmp_path, monkeypatch):
    st = Store(tmp_path / "c.sqlite")
    run(st, {"llmbar": ["natural"]}, "m1_llmbar")
    run(st, {"mtbench": ["clear"]}, "m1_mtbench", temperature=0.7)    # changes replies: another setup
    assert combine.combine(st) == []
    run(st, {"mtbench": ["clear"]}, "m1_mtbench")
    rid = combine.combine(st)[0]["run_id"]

    root = tmp_path / "repo" / "results"
    assert archive.export_run(st, rid, root) is None
    archive.export_all(st, root)
    assert all("combined" not in p.name for p in root.rglob("*"))

    import judgebias.web.app as webapp
    monkeypatch.setattr(webapp, "store", st)
    cl = TestClient(webapp.app)
    assert cl.post(f"/api/runs/{rid}/resume").status_code == 400
    assert cl.post(f"/api/runs/{rid}/partial").status_code == 400
    assert cl.get(f"/api/runs/{rid}/evals", params={"dataset": "mtbench", "limit": 5}).json()["rows"][0]["dataset"] == "mtbench"

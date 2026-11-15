import time

from fastapi.testclient import TestClient


def test_web_flow(tmp_path, monkeypatch):
    import judgebias.web.app as webapp
    from judgebias.store import Store

    monkeypatch.setattr(webapp, "store", Store(tmp_path / "web.sqlite"))
    c = TestClient(webapp.app)
    meta = c.get("/api/meta").json()
    assert "llmbar" in meta["datasets"] and meta["keys"]["mock"] is True
    cfg = {**meta["defaults"], "name": "web test", "n_per_subset": 6, "cues": ["position", "recency"],
           "formats": ["none", "warned", "evidence"]}
    assert c.post("/api/estimate", json={"config": cfg}).json()["items"] == 6
    assert c.post("/api/estimate", json={"config": {**cfg, "cues": ["bogus"]}}).status_code == 400
    rid = c.post("/api/runs", json={"config": cfg}).json()["id"]
    for _ in range(200):
        r = c.get(f"/api/runs/{rid}").json()
        if r["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert r["status"] == "done", r.get("error")
    assert any(row["condition"] == "evidence" for row in r["metrics"]["table"])
    ev = c.get(f"/api/runs/{rid}/evals", params={"cue": "recency", "condition": "none"}).json()
    assert ev["rows"] and c.get(f"/api/calls/{ev['rows'][0]['call_key']}").json()["user"].startswith("# Instruction")
    assert c.get(f"/api/runs/{rid}/export/metrics.csv").text.startswith("dataset,")
    assert c.get(f"/api/runs/{rid}/export/evals.csv").status_code == 200
    assert c.get(f"/api/runs/{rid}/evals", params={"limit": 1, "dataset": "llmbar"}).status_code == 200
    assert c.get("/").status_code == 200
    assert c.delete(f"/api/runs/{rid}").json()["ok"] and c.get(f"/api/runs/{rid}").status_code == 404


def test_partial_results_endpoint(tmp_path, monkeypatch):
    import judgebias.web.app as webapp
    from judgebias.store import Store

    st = Store(tmp_path / "web2.sqlite")
    monkeypatch.setattr(webapp, "store", st)
    c = TestClient(webapp.app)
    cfg = {**c.get("/api/meta").json()["defaults"], "name": "never ran", "n_per_subset": 5, "cues": ["position"],
           "formats": ["none"]}
    rid = st.create_run("never ran", cfg)
    st.update_run(rid, status="interrupted")
    assert c.post(f"/api/runs/{rid}/partial").json()["ok"]
    for _ in range(100):
        r = c.get(f"/api/runs/{rid}").json()
        if r.get("metrics"):
            break
        time.sleep(0.05)
    assert r["metrics"]["partial"] and r["metrics"]["coverage"] == 0 and r["status"] == "interrupted"


def test_runs_list_survives_old_and_odd_metrics(tmp_path, monkeypatch):
    """Regression: runs scored by an older version (delta_vs_plain, no delta_vs_none) made /api/runs 500."""
    import judgebias.web.app as webapp
    from judgebias.store import Store

    st = Store(tmp_path / "old.sqlite")
    monkeypatch.setattr(webapp, "store", st)
    webapp._summaries.clear()
    c = TestClient(webapp.app)
    cfg = c.get("/api/meta").json()["defaults"]
    old = {"table": [
        {"dataset": "llmbar", "scope": "all", "cue": "recency", "receiver": "judge", "condition": "none", "accuracy": 0.7,
         "cue_pull": 0.2},
        {"dataset": "llmbar", "scope": "all", "cue": "recency", "receiver": "judge", "condition": "evidence",
         "accuracy": 0.8, "delta_vs_plain": 0.1, "delta_lo": 0.02, "delta_hi": 0.18, "delta_significant": True},
        {"dataset": "llmbar", "scope": "all", "cue": "recency", "receiver": "meta", "condition": "evidence",
         "accuracy": 0.82, "delta_vs_plain": 0.12, "delta_lo": 0.03, "delta_hi": 0.2, "delta_significant": True,
         "meta_gain_vs_same_format_judge": 0.02}], "notes": [],
        "profiles": {"llmbar": {"recency": {"n": 10, "favored": 0, "favored_desc": "newer", "misled_rate": 0.3,
                                            "other_err": 0.2, "noise": 0.0, "pull": 0.1, "detectable": True}}}}
    a = st.create_run("old", cfg); st.update_run(a, status="done", metrics=old)
    b = st.create_run("broken", cfg); st.update_run(b, status="done", metrics={"table": [{"scope": "all"}]})
    st.create_run("never ran", cfg)
    runs = c.get("/api/runs")
    assert runs.status_code == 200 and len(runs.json()) == 3
    s = next(r for r in runs.json() if r["id"] == a)["summary"]
    assert s["best"]["condition"] == "evidence" and s["best"]["receiver"] == "judge"   # meta row has no delta now
    r = c.get(f"/api/runs/{a}").json()["metrics"]
    rows = {(x["receiver"], x["condition"]): x for x in r["table"]}
    assert r["legacy"] and "older version" in r["notes"][0]
    assert rows[("judge", "evidence")]["delta_vs_none"] == 0.1
    assert "delta_vs_none" not in rows[("meta", "evidence")] and rows[("meta", "evidence")]["meta_gain"] == 0.02
    assert next(x for x in runs.json() if x["id"] == b)["summary"] is None
    p = r["profiles"]["llmbar"]["recency"]          # the old weak test is not shown as a detection
    assert p["legacy"] and p["detectable"] is False and p["err_v0"] == 0.3 and p["err_v1"] == 0.2


def test_browser_rebuilds_every_call_for_an_item(tmp_path, monkeypatch):
    """The Prompts & replies browser: probe calls are found by rebuilding their prompts, and every
    format / meta-agent / baseline verdict for the item comes back with a call to open."""
    import judgebias.web.app as webapp
    from judgebias.store import Store

    monkeypatch.setattr(webapp, "store", Store(tmp_path / "b.sqlite"))
    c = TestClient(webapp.app)
    cfg = {**c.get("/api/meta").json()["defaults"], "name": "browse", "n_per_subset": 6, "profile_mode": "split", "cues": ["position", "recency"],
           "formats": ["none", "plain", "evidence"], "baselines": ["swap_tie", "blind"]}
    rid = c.post("/api/runs", json={"config": cfg}).json()["id"]
    for _ in range(200):
        if c.get(f"/api/runs/{rid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    lst = c.get(f"/api/runs/{rid}/items").json()
    assert len(lst["items"]) == 6 and {i["split"] for i in lst["items"]} == {"profile", "eval"}
    assert all(p["found"] for it in lst["items"] for p in it["plain"].values())     # every plain probe located
    ev = next(i for i in lst["items"] if i["split"] == "eval")
    d = c.get(f"/api/runs/{rid}/items/{ev['id']}").json()
    rec = d["probes"]["recency"]["cue_on_bad"]["calls"]
    assert set(rec) == {"run0", "run1", "swapped", "nolabel", "nolabel_swapped"}
    assert set(d["probes"]["position"]["cue_on_good"]["calls"]) == {"run0", "run1", "swapped"}
    call = c.get(f"/api/calls/{rec['nolabel']['key']}").json()
    assert "[Metadata:" not in call["user"]                                           # labels really removed
    conds = {(r["cue"], r["receiver"], r["condition"]) for r in d["conditions"]}
    assert {("recency", "meta", "evidence"), ("recency", "judge", "plain"), ("recency", "judge", "blind")} <= conds
    meta = next(r for r in d["conditions"] if r["receiver"] == "meta" and r["condition"] == "evidence")
    assert meta["call_key"] and meta["judge_call_key"] and meta["good_letter"] in ("A", "B")
    prof = next(i for i in lst["items"] if i["split"] == "profile")
    pd = c.get(f"/api/runs/{rid}/items/{prof['id']}").json()
    pc = pd["probes"]["recency"]["cue_on_good"]["calls"]
    # profile items get only run 0 and the re-run; "labels removed" is the same prompt as the no-cue call, so it shows
    assert pd["conditions"] == [] and {"run0", "run1"} <= set(pc) and "swapped" not in pc
    assert c.get(f"/api/runs/{rid}/items/nope").status_code == 404


def test_meta_lists_featured_presets_first():
    import judgebias.web.app as webapp
    from judgebias.config import FEATURED
    c = TestClient(webapp.app)
    ps = c.get("/api/meta").json()["presets"]
    assert [p["id"] for p in ps[:len(FEATURED)]] == list(FEATURED)
    assert {p["featured"] for p in ps[len(FEATURED):]} == {False}

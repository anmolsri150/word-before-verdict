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

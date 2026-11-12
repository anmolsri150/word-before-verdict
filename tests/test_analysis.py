"""Claude analysis: the brief, parsing replies, the Claude Code path (with a fake CLI), and the web API."""
import asyncio
import json
import os
import stat
import time

from fastapi.testclient import TestClient

from judgebias import analysis
from judgebias.config import RunConfig
from judgebias.engine import Runner
from judgebias.providers import ModelSettings
from judgebias.store import Store

REPLY = {"headline": "Evidence helps.", "summary": "s", "hypotheses": [{"id": "H1", "verdict": "supported", "evidence": "e"}],
         "findings": [{"title": "t", "detail": "d", "rq": "RQ1", "cue": "recency", "direction": "helps"}],
         "caveats": ["small n"], "next_steps": ["more items"]}


def finished_run(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    c = RunConfig(name="t", datasets={"llmbar": ["natural"]}, n_per_subset=10, cues=["recency"],
                  formats=["none", "warned", "evidence"], baselines=["swap_tie"],
                  judge=ModelSettings("mock", "biased-judge-v1"))
    c.validate()
    rid = store.create_run(c.name, c.to_dict())
    asyncio.run(Runner(store, rid, c).run())
    return store, rid


def test_brief_is_self_contained(tmp_path):
    store, rid = finished_run(tmp_path)
    b = analysis.build_brief(store.get_run(rid))
    for needle in ("RQ1", "H5", "delta_vs_none", "Bias profile", "```csv", "llmbar,all,recency,judge,evidence",
                   '"hypotheses"', "mock/biased-judge-v1"):
        assert needle in b, needle
    header = b.split("```csv\n")[1].splitlines()[0].split(",")
    assert header[:5] == ["dataset", "scope", "cue", "receiver", "condition"] and "meta_gain" in header


def test_brief_needs_results(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    rid = store.create_run("empty", RunConfig().to_dict())
    try:
        analysis.build_brief(store.get_run(rid))
    except ValueError as e:
        assert "no results yet" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_parse_reply_variants():
    raw = json.dumps(REPLY)
    assert analysis.parse_analysis(raw)["headline"] == "Evidence helps."
    assert analysis.parse_analysis(f"Here you go:\n```json\n{raw}\n```\nDone.")["caveats"] == ["small n"]
    assert analysis.parse_analysis("Sure. " + raw + " Hope that helps")["findings"][0]["title"] == "t"
    assert analysis.parse_analysis('{"headline": "x"}')["hypotheses"] == []        # missing lists are filled in
    assert analysis.parse_analysis("The evidence format looks best.") is None       # prose is kept as text


def fake_claude(tmp_path, monkeypatch, body: str):
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{exe.parent}{os.pathsep}{os.environ['PATH']}")


def test_claude_code_path_saves_a_structured_analysis(tmp_path, monkeypatch):
    store, rid = finished_run(tmp_path)
    # the fake CLI checks it was handed the brief on stdin, then answers in the requested shape
    fake_claude(tmp_path, monkeypatch, f"grep -q 'Metrics table' || exit 3\ncat <<'JSON'\n{json.dumps(REPLY)}\nJSON\n")
    rec = analysis.analyze(store, rid, "claude_code")
    assert rec["source"] == "claude_code" and rec["data"]["headline"] == "Evidence helps."
    assert store.latest_analysis(rid)["id"] == rec["id"] and rid in store.runs_with_analysis()


def test_claude_code_failure_is_reported(tmp_path, monkeypatch):
    store, rid = finished_run(tmp_path)
    fake_claude(tmp_path, monkeypatch, "cat > /dev/null\necho 'not logged in' >&2\nexit 1\n")
    try:
        analysis.analyze(store, rid, "claude_code")
    except RuntimeError as e:
        assert "not logged in" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
    assert store.latest_analysis(rid) is None


def test_web_analysis_flow(tmp_path, monkeypatch):
    import judgebias.web.app as webapp
    store, rid = finished_run(tmp_path)
    monkeypatch.setattr(webapp, "store", store)
    webapp._analysis_jobs.clear()
    fake_claude(tmp_path, monkeypatch, f"cat > /dev/null\ncat <<'JSON'\n{json.dumps(REPLY)}\nJSON\n")
    c = TestClient(webapp.app)
    assert "Metrics table" in c.get(f"/api/runs/{rid}/analysis/brief").text
    st = c.get(f"/api/runs/{rid}/analysis").json()
    assert st["analyses"] == [] and st["options"]["claude_code"] is True
    assert c.post(f"/api/runs/{rid}/analysis", json={"via": "claude_code"}).json()["job"]["status"] in ("running", "done")
    for _ in range(100):
        st = c.get(f"/api/runs/{rid}/analysis").json()
        if st["job"]["status"] != "running":
            break
        time.sleep(0.05)
    assert st["job"]["status"] == "done" and st["analyses"][0]["data"]["headline"] == "Evidence helps."
    # pasting a reply by hand; prose is stored as text
    st = c.post(f"/api/runs/{rid}/analysis", json={"via": "paste", "text": "Looks like evidence wins."}).json()
    assert len(st["analyses"]) == 2 and st["analyses"][0]["data"] is None and st["analyses"][0]["source"] == "pasted"
    assert c.post(f"/api/runs/{rid}/analysis", json={"via": "paste", "text": " "}).status_code == 400
    row = next(r for r in c.get("/api/runs").json() if r["id"] == rid)
    assert row["analyzed"] and row["summary"]["plain_accuracy"] is not None
    assert c.delete(f"/api/analyses/{st['analyses'][0]['id']}").json()["ok"]
    assert len(c.get(f"/api/runs/{rid}/analysis").json()["analyses"]) == 1


def test_cli_print_and_save(tmp_path, monkeypatch, capsys):
    import judgebias.cli as cli
    store, rid = finished_run(tmp_path)
    monkeypatch.setattr(cli, "DB", tmp_path / "db.sqlite")
    assert cli.main(["analyze", str(rid), "--print"]) == 0 and "Metrics table" in capsys.readouterr().out
    f = tmp_path / "reply.json"
    f.write_text(json.dumps(REPLY))
    assert cli.main(["analyze", str(rid), "--save", str(f)]) == 0
    assert "H1: supported" in capsys.readouterr().out and Store(tmp_path / "db.sqlite").latest_analysis(rid)["source"] == "pasted"


def test_openrouter_preset_and_extra_body():
    from judgebias.config import preset_config
    from judgebias.providers import make_provider
    c = RunConfig.from_dict(preset_config("rerun_openrouter_gemma26b"))
    j = c.judge
    assert j.api_key_env == "OPENROUTER_API_KEY" and j.logprobs and j.extra_body["provider"]["require_parameters"]
    kw = make_provider(j)._kwargs("s", "u", set())
    assert kw["extra_body"]["provider"]["quantizations"] == ["bf16"] and kw["logprobs"] is True
    # extra_body is part of the cache key only when set, so older cache entries stay valid
    assert "extra_body" in j.cache_signature() and "extra_body" not in ModelSettings("mock", "m").cache_signature()

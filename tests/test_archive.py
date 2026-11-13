"""Runs as files under results/: export, import on another machine, and no clashes between people."""
import asyncio
import json

from judgebias import analysis, archive
from judgebias.config import RunConfig
from judgebias.engine import Runner
from judgebias.providers import ModelSettings
from judgebias.store import Store


def make_run(store, name="t", n=8):
    c = RunConfig(name=name, datasets={"llmbar": ["natural"]}, n_per_subset=n, cues=["recency"],
                  formats=["none", "evidence"], baselines=["swap_tie"], judge=ModelSettings("mock", "biased-judge-v1"))
    c.validate()
    rid = store.create_run(c.name, c.to_dict())
    asyncio.run(Runner(store, rid, c).run())
    return rid


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_export_then_import_on_another_machine(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "results"
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "Anmol S")
    a = Store(tmp_path / "a.sqlite")
    rid = make_run(a)
    folder = archive.export_run(a, rid, root)
    assert folder.parent.name == "anmol-s" and folder.name.endswith(json.loads((folder / "run.json").read_text())["uid"][:8])
    head = json.loads((folder / "run.json").read_text())
    assert head["author"] == "anmol-s" and head["counts"]["evals"] == a.count_evals(rid) and head["counts"]["calls"] > 0
    assert {"run.json", "metrics.json", "evals.jsonl.gz", "calls-000.jsonl.gz"} <= set(files(folder))
    before = files(folder)
    archive.export_run(a, rid, root)
    assert files(folder) == before                      # same bytes: re-exporting makes no git diff

    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "teammate")
    b = Store(tmp_path / "b.sqlite")
    make_run(b, "their own run")                         # so local ids differ between the two machines
    out = archive.import_all(b, root)
    assert out["runs"] == 1 and archive.import_all(b, root)["runs"] == 0      # importing twice adds nothing
    new = max(r["id"] for r in b.list_runs())
    got, src = b.get_run(new), a.get_run(rid)
    assert got["name"] == src["name"] and got["metrics"]["table"] == src["metrics"]["table"]
    assert b.count_evals(new) == a.count_evals(rid)
    e = next(x for x in b.get_evals(new, limit=50) if x["call_key"])
    assert b.get_call(e["call_key"])["user"] == a.get_call(e["call_key"])["user"]   # prompts came across
    assert archive.run_authors(b)[new] == {"author": "anmol-s", "theirs": True, "path": str(folder.relative_to(root))}
    # the teammate's export pass writes their own run and leaves the imported one alone
    assert archive.export_all(b, root) == 1
    assert files(folder) == before and len(list((root / "teammate").iterdir())) == 1


def test_two_people_never_write_the_same_folder(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "results"
    stores = {}
    for who in ("ana", "ben"):                           # same local run id (1), same config, same minute
        monkeypatch.setenv("JUDGEBIAS_AUTHOR", who)
        stores[who] = Store(tmp_path / f"{who}.sqlite")
        assert make_run(stores[who], "same name") == 1
        archive.export_run(stores[who], 1, root)
    folders = sorted(p.parent.relative_to(root).as_posix() for p in root.glob("*/*/run.json"))
    assert len(folders) == 2 and folders[0].startswith("ana/") and folders[1].startswith("ben/")
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ana")
    assert archive.import_all(stores["ana"], root)["runs"] == 1 and len(stores["ana"].list_runs()) == 2


def test_changing_someone_elses_run_saves_a_copy_under_your_name(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "results"
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ana")
    a = Store(tmp_path / "a.sqlite")
    theirs = archive.export_run(a, make_run(a), root)
    snapshot = files(theirs)
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ben")
    b = Store(tmp_path / "b.sqlite")
    archive.import_all(b, root)
    rid = b.list_runs()[0]["id"]
    assert archive.export_run(b, rid, root) is None      # untouched: nothing written
    b.update_run(rid, name="ben re-scored this")         # e.g. resumed or re-run from cache
    mine = archive.export_run(b, rid, root)
    assert mine.parent.name == "ben" and files(theirs) == snapshot
    assert json.loads((mine / "run.json").read_text())["forked_from"] == json.loads((theirs / "run.json").read_text())["uid"]
    # ana's untouched original comes back as its own run, next to ben's copy
    assert archive.import_all(b, root)["runs"] == 1
    assert sorted(v["author"] for v in archive.run_authors(b).values()) == ["ana", "ben"]


def test_analyses_are_one_file_each_and_travel(tmp_path, monkeypatch):
    root = tmp_path / "repo" / "results"
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ana")
    a = Store(tmp_path / "a.sqlite")
    a.archive_dir = root
    rid = make_run(a)                                    # autosaved because the store mirrors to files
    folder = root / archive.run_authors(a)[rid]["path"]
    assert (folder / "run.json").exists()
    analysis.save_reply(a, rid, "pasted", None, json.dumps({"headline": "from ana"}))
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ben")
    b = Store(tmp_path / "b.sqlite")
    b.archive_dir = root
    archive.import_all(b, root)
    rb = b.list_runs()[0]["id"]
    assert b.latest_analysis(rb)["data"]["headline"] == "from ana"
    analysis.save_reply(b, rb, "pasted", None, json.dumps({"headline": "from ben"}))   # a second file, no clash
    assert len(list((folder / "analyses").glob("*.json"))) == 2
    monkeypatch.setenv("JUDGEBIAS_AUTHOR", "ana")
    assert archive.import_all(a, root)["analyses"] == 1
    assert {x["data"]["headline"] for x in a.list_analyses(rid)} == {"from ana", "from ben"}
    # deleting: your own run removes its folder; an analysis removes its file and stays gone after a re-scan
    gone = a.latest_analysis(rid)
    archive.forget_analysis(a, gone["id"], root); a.delete_analysis(gone["id"])
    assert len(list((folder / "analyses").glob("*.json"))) == 1 and archive.import_all(a, root)["analyses"] == 0
    archive.forget_run(a, rid, root); a.delete_run(rid)
    assert not folder.exists()
    archive.forget_run(b, rb, root); b.delete_run(rb)    # someone else's: hidden locally, never re-imported
    assert archive.import_all(b, root)["runs"] == 0

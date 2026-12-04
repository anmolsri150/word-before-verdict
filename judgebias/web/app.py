"""Local web app: launch runs, watch progress, browse past runs and raw calls.

Start with:  python -m judgebias.cli serve   (binds to 127.0.0.1:8000)
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import analysis as analysis_mod
from .. import archive as archive_mod
from .. import browse as browse_mod
from .. import data as data_mod
from ..cli import COLS
from ..config import BASELINES, PRESETS, RECEIVERS, RunConfig, preset_config, preset_list
from ..cues import CUES
from ..engine import RunCancelled, Runner, estimate
from ..metrics import upgrade_metrics
from ..env import KNOWN_KEYS, load_env, save_key
from ..prompts import FORMAT_INFO, FORMATS
from ..providers import KEY_ENV, PROVIDERS, ModelSettings, make_provider
from ..store import Store

ROOT = Path(__file__).resolve().parent.parent.parent
STATIC = Path(__file__).resolve().parent / "static"
DB = ROOT / "runs" / "judgebias.db"

load_env()
RESULTS = ROOT / "results"
store = Store(DB)
NO_SYNC = os.environ.get("JUDGEBIAS_NO_SYNC") == "1"      # tests: never touch results/
store.archive_dir = None if NO_SYNC else RESULTS           # every scored run is mirrored to files under results/
app = FastAPI(title="judgebias")
_sync_state: dict = {"status": "idle", "last": None, "error": None}


def _sync_results() -> None:
    """Load teammates' runs from results/ and write out any local run not there yet."""
    if _sync_state["status"] == "running":
        return
    _sync_state.update(status="running", error=None)
    try:
        _sync_state["last"] = archive_mod.sync(store, RESULTS)
        # runs scored by an older metrics version get the new columns from their stored verdicts
        _sync_state["last"]["rescored"] = archive_mod.rescore_all(store, RESULTS)
        _sync_state["status"] = "idle"
    except Exception as e:  # noqa: BLE001
        _sync_state.update(status="failed", error=f"{type(e).__name__}: {e}")
_active: dict[int, dict] = {}   # run_id -> {"thread", "cancel", "runner"}

# Runs that were 'running' when the server died can be resumed from cache.
for _r in store.list_runs():
    if _r["status"] in ("running", "queued", "pausing"):
        store.update_run(_r["id"], status="interrupted")


if not NO_SYNC:
    threading.Thread(target=_sync_results, daemon=True, name="results-sync").start()


def _snapshot(run_id: int, cfg: RunConfig, final_status: str | None) -> None:
    """Rebuild results from cached calls only (no API traffic)."""
    try:
        asyncio.run(Runner(store, run_id, cfg, snapshot=True, final_status=final_status).run())
    except Exception as e:  # noqa: BLE001
        store.update_run(run_id, error=f"could not build partial results: {type(e).__name__}: {e}")


def _start(run_id: int, cfg: RunConfig) -> None:
    cancel = threading.Event()
    runner = Runner(store, run_id, cfg, cancel)
    entry = {"cancel": cancel, "runner": runner, "pausing": False}

    def target():
        try:
            asyncio.run(runner.run())
        except RunCancelled:
            if entry["pausing"]:
                runner.prog["phase"] = "building partial results"
                store.update_run(run_id, status="pausing", progress=runner.prog)
                _snapshot(run_id, cfg, final_status="paused")
                runner.prog["phase"] = "paused"
                store.update_run(run_id, progress=runner.prog)
        except Exception:  # noqa: BLE001  status/error already written by the runner
            pass
        finally:
            _active.pop(run_id, None)

    t = threading.Thread(target=target, daemon=True, name=f"run-{run_id}")
    entry["thread"] = t
    _active[run_id] = entry
    t.start()


class StartBody(BaseModel):
    config: dict


class KeyBody(BaseModel):
    name: str
    value: str


class AnalysisBody(BaseModel):
    via: str = "claude_code"          # claude_code | api | paste
    model: str | None = None
    text: str | None = None           # the reply, when via == "paste"


_analysis_jobs: dict[int, dict] = {}   # run_id -> {"status", "via", "started", "error"}
_summaries: dict[int, tuple] = {}      # run_id -> (updated, summary)


def _summary(r: dict) -> dict | None:
    """A few headline numbers for the runs list, cached until the run changes. Never raises:
    a run whose metrics can't be summarized just shows no summary."""
    hit = _summaries.get(r["id"])
    if hit and hit[0] == r["updated"]:
        return hit[1]
    try:
        out = _build_summary(r["id"])
    except Exception:  # noqa: BLE001
        out = None
    _summaries[r["id"]] = (r["updated"], out)
    return out


def _build_summary(run_id: int) -> dict | None:
    full = store.get_run(run_id) or {}
    metrics = upgrade_metrics(full.get("metrics")) or {}
    table = [x for x in (metrics.get("table") or []) if x.get("scope") == "all"]
    out = None
    if table:
        plain = [x["accuracy"] for x in table if x["receiver"] == "judge" and x["condition"] == "none"
                 and x["cue"] != "nocue" and x.get("accuracy") is not None]
        pull = [abs(x["cue_pull"]) for x in table if x["receiver"] == "judge" and x["condition"] == "none"
                and x.get("cue_pull") is not None]
        sig = [x for x in table if x.get("delta_significant") and x.get("delta_vs_none") is not None]
        best = max(sig, key=lambda x: x["delta_vs_none"], default=None)
        worst = min(sig, key=lambda x: x["delta_vs_none"], default=None)
        out = {"plain_accuracy": sum(plain) / len(plain) if plain else None,
               "max_cue_pull": max(pull) if pull else None,
               "partial": bool(metrics.get("partial")),
               "best": {k: best[k] for k in ("dataset", "cue", "receiver", "condition", "delta_vs_none")}
               if best and best["delta_vs_none"] > 0 else None,
               "worst": {k: worst[k] for k in ("dataset", "cue", "receiver", "condition", "delta_vs_none")}
               if worst and worst["delta_vs_none"] < 0 else None}
    return out


@app.get("/api/meta")
def meta():
    return {
        "providers": PROVIDERS, "cues": {k: v["values"] for k, v in CUES.items()},
        "formats": FORMATS, "format_info": FORMAT_INFO, "receivers": RECEIVERS, "baselines": BASELINES,
        "datasets": data_mod.available(),
        "keys": {p: any(os.environ.get(k) for k in ks) if ks else True for p, ks in KEY_ENV.items()},
        "defaults": RunConfig().to_dict(),
        "presets": preset_list(),
        "analysis": analysis_mod.options(),
        "key_names": {k: bool(os.environ.get(k)) for k in KNOWN_KEYS},
        "hypotheses": [{"id": h, "rq": rq, "text": t} for h, rq, t in analysis_mod.HYPOTHESES],
    }


@app.get("/api/presets/{name}")
def get_preset(name: str):
    if name not in PRESETS:
        raise HTTPException(404)
    cfg = preset_config(name)
    try:
        est = estimate(RunConfig.from_dict(cfg))
    except Exception as e:  # noqa: BLE001
        est = {"error": str(e)}
    return {"config": cfg, "estimate": est}


@app.get("/api/models")
async def models(provider: str, base_url: str | None = None):
    try:
        prov = make_provider(ModelSettings(provider, "x", base_url=base_url))
        return {"models": await asyncio.wait_for(prov.list_models(), timeout=30)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"{type(e).__name__}: {e}") from e


@app.post("/api/keys")
def set_key(body: KeyBody):
    if body.name not in KNOWN_KEYS:
        raise HTTPException(400, "unknown key name")
    save_key(body.name, body.value.strip())
    return {"ok": True}


@app.post("/api/estimate")
def api_estimate(body: StartBody):
    try:
        return estimate(RunConfig.from_dict(body.config))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e)) from e


@app.post("/api/runs")
def create_run(body: StartBody):
    try:
        cfg = RunConfig.from_dict(body.config)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, str(e)) from e
    run_id = store.create_run(cfg.name, cfg.to_dict())
    _start(run_id, cfg)
    return {"id": run_id}


@app.get("/api/runs")
def list_runs():
    analyzed = store.runs_with_analysis()
    owners = archive_mod.run_authors(store)
    out = []
    for r in store.list_runs():
        cfg = r.get("config") or {}
        row = {k: r.get(k) for k in ("id", "name", "created", "updated", "status", "progress", "error")}
        if r["id"] in _active:
            row["progress"] = _active[r["id"]]["runner"].prog
        row |= {"judge": cfg.get("judge"), "active": r["id"] in _active, "cues": cfg.get("cues"),
                "formats": cfg.get("formats"), "receivers": cfg.get("receivers"),
                "datasets": list((cfg.get("datasets") or {})), "summary": _summary(r),
                "author": owners.get(r["id"], {}).get("author"), "theirs": owners.get(r["id"], {}).get("theirs", False),
                "folder": owners.get(r["id"], {}).get("path"),
                "analyzed": r["id"] in analyzed, "analyzing": _analysis_jobs.get(r["id"], {}).get("status") == "running"}
        out.append(row)
    return out


@app.get("/api/runs/{run_id}")
def get_run(run_id: int):
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    if run_id in _active:
        r["progress"] = _active[run_id]["runner"].prog
    r["active"] = run_id in _active
    r["metrics"] = upgrade_metrics(r.get("metrics"))
    return r


@app.post("/api/runs/{run_id}/pause")
def pause_run(run_id: int):
    """Stop sending calls, then rebuild results from what finished. Resume continues later."""
    if run_id not in _active:
        raise HTTPException(400, "run is not active")
    _active[run_id]["pausing"] = True
    _active[run_id]["cancel"].set()
    return {"ok": True}


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: int):
    return pause_run(run_id)


def _not_combined(r: dict) -> None:
    if (r.get("config") or {}).get("combined"):
        raise HTTPException(400, "this run combines other runs; refresh it with: python -m judgebias.cli combine")


@app.post("/api/runs/{run_id}/partial")
def partial_results(run_id: int):
    """Partial results for an interrupted / failed / paused run, from cached calls only."""
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    if run_id in _active:
        raise HTTPException(400, "pause the run first")
    _not_combined(r)
    cfg = RunConfig.from_dict(r["config"])
    status = r["status"] if r["status"] not in ("running", "queued") else "paused"
    threading.Thread(target=_snapshot, args=(run_id, cfg, status), daemon=True).start()
    return {"ok": True}


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: int):
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    if run_id in _active:
        raise HTTPException(400, "already running")
    _not_combined(r)
    _start(run_id, RunConfig.from_dict(r["config"]))
    return {"ok": True}


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: int):
    if run_id in _active:
        raise HTTPException(400, "cancel the run first")
    if getattr(store, "archive_dir", None):
        archive_mod.forget_run(store, run_id, RESULTS)
    store.delete_run(run_id)
    return {"ok": True}


@app.get("/api/runs/{run_id}/evals")
def get_evals(run_id: int, cue: str = "", condition: str = "", receiver: str = "", dataset: str = "",
              correct: str = "", limit: int = 200, offset: int = 0):
    where = {"cue": cue, "condition": condition, "receiver": receiver, "dataset": dataset,
             "correct": int(correct) if correct in ("0", "1") else None}
    return {"rows": store.get_evals(run_id, where, limit=min(limit, 1000), offset=offset),
            "total": store.count_evals(run_id)}


@app.get("/api/runs/{run_id}/items")
def browse_items(run_id: int):
    """Every item in a run with the plain judge's verdict under each cue setup."""
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    try:
        return browse_mod.item_list(store, r)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, f"could not rebuild this run's items: {e}") from e


@app.get("/api/runs/{run_id}/items/{item_id}")
def browse_item(run_id: int, item_id: str):
    """One item: its answers, every probe call, and every format / meta-agent / baseline verdict."""
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    d = browse_mod.item_detail(store, r, item_id)
    if d is None:
        raise HTTPException(404, "item not in this run")
    return d


@app.get("/api/calls/{key}")
def get_call(key: str):
    c = store.get_call(key)
    if not c:
        raise HTTPException(404)
    c.pop("tokens", None)
    return c


@app.get("/api/runs/{run_id}/export/{kind}")
def export(run_id: int, kind: str):
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    if kind == "metrics.json":
        return Response(json.dumps(r.get("metrics"), indent=2), media_type="application/json",
                        headers={"Content-Disposition": f"attachment; filename=run{run_id}_metrics.json"})
    buf = io.StringIO()
    if kind == "metrics.csv":
        table = (r.get("metrics") or {}).get("table", [])
        keys = sorted({k for row in table for k in row},
                      key=lambda k: (k not in COLS, COLS.index(k) if k in COLS else 0, k))
        w = csv.DictWriter(buf, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    elif kind == "evals.csv":
        rows = store.get_evals(run_id, limit=10**7)
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0]))
            w.writeheader()
            for row in rows:
                row["extra"] = json.dumps(row["extra"])
                w.writerow(row)
    else:
        raise HTTPException(404)
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename=run{run_id}_{kind}"})


# ------------------------------------------------------------- analysis (Claude)
def _analysis_state(run_id: int) -> dict:
    job = _analysis_jobs.get(run_id)
    return {"job": job, "analyses": store.list_analyses(run_id), "options": analysis_mod.options()}


@app.get("/api/runs/{run_id}/analysis")
def get_analysis(run_id: int):
    if not store.get_run(run_id):
        raise HTTPException(404)
    return _analysis_state(run_id)


@app.get("/api/runs/{run_id}/analysis/brief")
def analysis_brief(run_id: int):
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    try:
        return PlainTextResponse(analysis_mod.build_brief(r))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/runs/{run_id}/analysis")
def start_analysis(run_id: int, body: AnalysisBody):
    """Ask Claude to analyze this run (Claude Code CLI or the API), or save a pasted reply."""
    r = store.get_run(run_id)
    if not r:
        raise HTTPException(404)
    if body.via == "paste":
        try:
            analysis_mod.save_reply(store, run_id, "pasted", body.model, body.text or "")
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return _analysis_state(run_id)
    if body.via not in ("claude_code", "api"):
        raise HTTPException(400, "via must be claude_code, api or paste")
    if _analysis_jobs.get(run_id, {}).get("status") == "running":
        raise HTTPException(400, "an analysis of this run is already in progress")
    try:
        analysis_mod.build_brief(r)   # fail now, with a clear message, if there are no results yet
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    import time as _time
    job = {"status": "running", "via": body.via, "model": body.model, "started": _time.time(), "error": None}
    _analysis_jobs[run_id] = job

    def target():
        try:
            analysis_mod.analyze(store, run_id, body.via, body.model)
            job["status"] = "done"
        except subprocess.TimeoutExpired:
            job.update(status="failed", error="Claude did not answer within 15 minutes.")
        except Exception as e:  # noqa: BLE001
            job.update(status="failed", error=f"{type(e).__name__}: {e}"[:1500])

    threading.Thread(target=target, daemon=True, name=f"analysis-{run_id}").start()
    return _analysis_state(run_id)


@app.get("/api/results/sync")
def results_state():
    return _sync_state | {"folder": str(RESULTS), "author": archive_mod.author(ROOT)}


@app.post("/api/results/sync")
def results_sync():
    """After a git pull: load new runs and analyses from results/. Also writes out local runs."""
    if NO_SYNC:
        raise HTTPException(400, "file sync is turned off (JUDGEBIAS_NO_SYNC=1)")
    _sync_results()
    return results_state()


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: int):
    if getattr(store, "archive_dir", None):
        archive_mod.forget_analysis(store, analysis_id, RESULTS)
    store.delete_analysis(analysis_id)
    return {"ok": True}


@app.post("/api/data/prepare")
def prepare_data():
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_data.py")], capture_output=True,
                       text=True, timeout=600)
    return {"ok": p.returncode == 0, "log": (p.stdout + p.stderr)[-4000:], "datasets": data_mod.available()}


@app.get("/api/data/stats")
def data_stats():
    path = ROOT / "data" / "processed" / "stats.json"
    return json.loads(path.read_text()) if path.exists() else {}


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

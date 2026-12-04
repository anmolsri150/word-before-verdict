"""One run per model: merge the single-dataset runs of a sweep into one multi-dataset run.

The sweeps run every benchmark as its own run (fullpipe_<model>_<dataset>_...). Everything the
pipeline computes is per dataset (the item sample, the CV folds, the bias profile, the notes and
every metrics row), so a run over several datasets is exactly those runs side by side. This copies
their evaluations, metrics tables, profiles and notes into one combined run, without calling a
model or re-scoring anything, and leaves the source runs as they are.

    python -m judgebias.cli combine            # create or refresh every combined run
    python -m judgebias.cli combine --dry-run  # only show what would be combined

Runs are grouped when everything that changes the judge's replies matches (model, sampling
settings, cues, formats, CV design, sample size, seed, ...); the server URL, logprobs and
parallelism may differ. Per dataset the latest finished run is used. Running it again after more
datasets finish refreshes each combined run in place (same run id). Combined runs are views: they
are not written to results/ (each source run already is) and cannot be resumed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from collections import defaultdict

from .metrics import upgrade_metrics
from .providers import ModelSettings

# Settings that don't change what the judge replies: where it was served, whether logprobs were
# requested, rate limits. Runs that differ only in these are still the same experiment.
TRANSPORT = {"base_url", "api_key_env", "rpm", "tpm", "logprobs"}
IGNORED = {"name", "datasets", "concurrency", "price_in_per_m", "price_out_per_m", "combined"}
SUM_PROGRESS = ("done", "total", "cached", "dedup", "new_calls", "errors", "in_tokens", "out_tokens",
                "truncated", "truncated_lost")
SUM_USAGE = ("new_calls", "cached_calls", "reused_in_run", "in_tokens", "out_tokens", "errors", "seconds")


def _design(cfg: dict, with_models: bool = True) -> dict:
    """The config minus its datasets and anything that doesn't change the judge's replies."""
    out = {k: v for k, v in cfg.items() if k not in IGNORED}
    for role in ("judge", "meta"):
        if not with_models:
            out.pop(role, None)
        elif isinstance(out.get(role), dict):
            out[role] = {k: v for k, v in out[role].items() if k not in TRANSPORT}
    return out


def _sig(judge: dict) -> dict:
    return ModelSettings(**{k: v for k, v in judge.items() if k in ModelSettings.__dataclass_fields__}).cache_signature()


def _hash(d: dict) -> str:
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _name(sources: list[dict]) -> str:
    """fullpipe_granite4-2-8b_llmbar_cv_n40_... -> fullpipe_granite4-2-8b_combined_cv_n40_..."""
    names = set()
    for s in sources:
        base = s["name"].removesuffix(" (imported)")
        new = re.sub(rf"(^|_){re.escape(s['dataset'])}(_|$)", r"\1combined\2", base, count=1)
        names.add(new if new != base else None)
    if len(names) == 1 and None not in names:
        return names.pop()
    return f"{sources[0]['config']['judge']['model']}: combined"


def _merge_metrics(parts: list[tuple[str, dict]], note: str) -> dict:
    """(dataset, metrics) per source run -> one metrics dict, as a multi-dataset run would store it."""
    table, profiles, notes, flags = [], {}, set(), {}
    usage = {k: 0 for k in SUM_USAGE}
    cost, n_items, cv = 0.0, defaultdict(int), None
    for ds, m in parts:
        m = upgrade_metrics(m)
        table += [r for r in m["table"] if r.get("dataset") == ds]
        if ds in (m.get("profiles") or {}):
            profiles[ds] = m["profiles"][ds]
        notes.update(m.get("notes") or [])
        for k in ("legacy", "legacy_profile"):
            if m.get(k):
                flags[k] = True
        u = m.get("usage") or {}
        for k in SUM_USAGE:
            usage[k] += u.get(k) or 0
        cost = None if cost is None or u.get("cost_usd_this_run") is None else cost + u["cost_usd_this_run"]
        for k, v in (m.get("n_items") or {}).items():
            n_items[k] += v
        cv = cv or m.get("cv")
    usage["seconds"] = round(usage["seconds"], 1)
    usage["cost_usd_this_run"] = cost
    out = {"table": table, "profiles": profiles, "notes": [note, *sorted(notes)], "usage": usage,
           "n_items": dict(n_items), "partial": False, **flags}
    if cv:
        out["cv"] = cv
    return out


def _merge_progress(progs: list[dict]) -> dict:
    out = {k: sum((p or {}).get(k) or 0 for p in progs) for k in SUM_PROGRESS}
    started = [p["started"] for p in progs if p and p.get("started")]
    return {"phase": "done", **out, "started": min(started) if started else None, "last_error": None}


def plan(store) -> list[dict]:
    """One entry per group of finished single-dataset runs that can be combined (two or more datasets)."""
    singles, existing = [], {}
    for r in store.list_runs():                       # newest first
        cfg = r.get("config") or {}
        if cfg.get("combined"):
            existing[cfg["combined"]["key"]] = r
            continue
        if len(cfg.get("datasets") or {}) == 1 and cfg.get("judge"):
            singles.append(r)
    expected, groups = defaultdict(set), defaultdict(dict)
    for r in singles:
        cfg = r["config"]
        ds = next(iter(cfg["datasets"]))
        expected[_hash(_design(cfg, with_models=False))].add(ds)    # what the sweep as a whole covered
        if r["status"] == "done":
            groups[_hash(_design(cfg))].setdefault(ds, r)          # the latest finished run per dataset
    out = []
    for key, by_ds in groups.items():
        if len(by_ds) < 2:
            continue
        sources = [{**by_ds[ds], "dataset": ds} for ds in sorted(by_ds)]
        sweep = _hash(_design(sources[0]["config"], with_models=False))
        prev, missing = existing.get(key), sorted(expected[sweep] - set(by_ds))
        same = bool(prev) and prev["config"]["combined"].get("missing") == missing and (
            [(s["run_id"], s["updated"]) for s in prev["config"]["combined"]["runs"]]
            == [(s["id"], s["updated"]) for s in sources])
        out.append({"key": key, "name": _name(sources), "sources": sources, "existing": prev, "missing": missing,
                    "unchanged": same})
    return sorted(out, key=lambda g: g["name"])


def _write(store, g: dict) -> int:
    """Create or refresh the combined run for one group. Returns its run id."""
    full = {s["id"]: store.get_run(s["id"]) for s in g["sources"]}
    sigs = {s["dataset"]: _sig(full[s["id"]]["config"]["judge"]) for s in g["sources"]}
    common = max(sigs.values(), key=list(sigs.values()).count)   # the judge settings most datasets ran with
    base = next(full[s["id"]]["config"] for s in g["sources"] if sigs[s["dataset"]] == common)
    cfg = copy.deepcopy(base)
    cfg["name"] = g["name"]
    cfg["datasets"] = {s["dataset"]: full[s["id"]]["config"]["datasets"][s["dataset"]] for s in g["sources"]}
    # The item browser rebuilds probe cache keys from the judge settings, which include the server URL.
    judges = {s["dataset"]: full[s["id"]]["config"]["judge"] for s in g["sources"] if sigs[s["dataset"]] != common}
    cfg["combined"] = {"key": g["key"], "missing": g["missing"],
                       "runs": [{"run_id": s["id"], "dataset": s["dataset"], "name": s["name"], "updated": s["updated"]}
                                for s in g["sources"]]}
    if judges:
        cfg["combined"]["judges"] = judges
    note = (f"Combined view of {len(g['sources'])} single-dataset runs: "
            + ", ".join(f"{s['dataset']} #{s['id']}" for s in g["sources"])
            + ". Nothing was re-run or re-scored: each dataset's numbers, bias profile and CV folds are exactly "
              "those of its own run. Use the Dataset filter to look at one benchmark.")
    if g["missing"]:
        note += (f" Not included: {', '.join(g['missing'])} (no finished run with this setup yet). "
                 "Run `python -m judgebias.cli combine` again once it finishes.")
    metrics = _merge_metrics([(s["dataset"], full[s["id"]]["metrics"]) for s in g["sources"]], note)
    progress = _merge_progress([full[s["id"]]["progress"] for s in g["sources"]])
    now = time.time()
    with store._lock:
        c = store._conn
        ecols = [r[1] for r in c.execute("PRAGMA table_info(evals)") if r[1] != "run_id"]
        if g["existing"]:
            run_id = g["existing"]["id"]
            c.execute("UPDATE runs SET name=?, updated=?, status='done', config=?, progress=?, metrics=?, error=NULL "
                      "WHERE id=?", (g["name"], now, json.dumps(cfg), json.dumps(progress), json.dumps(metrics), run_id))
            c.execute("DELETE FROM evals WHERE run_id=?", (run_id,))
        else:
            run_id = c.execute("INSERT INTO runs(name, created, updated, status, config, progress, metrics) "
                               "VALUES (?,?,?,'done',?,?,?)",
                               (g["name"], now, now, json.dumps(cfg), json.dumps(progress), json.dumps(metrics))).lastrowid
        for s in g["sources"]:
            c.execute(f"INSERT INTO evals(run_id, {', '.join(ecols)}) SELECT ?, {', '.join(ecols)} FROM evals "
                      f"WHERE run_id=? AND dataset=? ORDER BY rowid", (run_id, s["id"], s["dataset"]))
        c.commit()
    return int(run_id)


def combine(store, dry_run: bool = False) -> list[dict]:
    """Create or refresh every combined run. Returns what was done per group."""
    out = []
    for g in plan(store):
        action = "unchanged" if g["unchanged"] else "update" if g["existing"] else "create"
        run_id = g["existing"]["id"] if g["existing"] else None
        if not dry_run and action != "unchanged":
            run_id = _write(store, g)
        out.append({"action": action, "run_id": run_id, "name": g["name"], "missing": g["missing"],
                    "sources": [(s["dataset"], s["id"]) for s in g["sources"]]})
    return out

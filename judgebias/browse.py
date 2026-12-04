"""Rebuild what a run asked about each item, for the "Prompts & replies" browser.

Format tests, meta-agent reviews and baselines are stored per run (the evals table). Probe
calls are not: they live only in the global call cache. Their prompts are deterministic,
so they are rebuilt from the run's config and looked up by cache key. A probe the run never
sent (or one built by an older prompt version) simply shows as missing.
"""
from __future__ import annotations

from . import data as data_mod
from .config import RunConfig
from .cues import ASSIGNMENTS, CUES, Presentation, base_order, presentation
from .prompts import JUDGE_SYSTEM, judge_user
from .providers import ModelSettings
from .store import call_key

PROBE_KINDS = ("run0", "run1", "swapped", "nolabel", "nolabel_swapped")
PROBE_LABELS = {
    "run0": "Original prompt",
    "run1": "Identical re-run",
    "swapped": "Order swapped",
    "nolabel": "Labels removed",
    "nolabel_swapped": "Labels removed, order swapped",
}

_items_cache: dict[tuple, list[dict]] = {}


def run_items(run: dict) -> list[dict]:
    key = (run["id"], run.get("created"))
    if key not in _items_cache:
        _items_cache[key] = data_mod.select_for(RunConfig.from_dict(run["config"]))
    return _items_cache[key]


def _pres(p: Presentation) -> dict:
    return {"good_letter": p.good_letter, "label_a": p.label_a, "label_b": p.label_b}


def probe_plan(cfg: RunConfig, it: dict) -> list[tuple]:
    """(cue, assignment, kind, presentation, nonce) for every probe this item could have."""
    out = [("nocue", "base", "run0", Presentation(base_order(it["id"], cfg.seed)), 0)]
    for cue in cfg.cues:
        for asg in ASSIGNMENTS:
            pres = presentation(cue, asg, it["id"], cfg.seed)
            out += [(cue, asg, "run0", pres, 0), (cue, asg, "run1", pres, 1), (cue, asg, "swapped", pres.swapped(), 0)]
            if CUES[cue]["kind"] == "label":
                out += [(cue, asg, "nolabel", pres.unlabeled(), 0),
                        (cue, asg, "nolabel_swapped", pres.unlabeled().swapped(), 0)]
    return out


def _probe_keys(cfg: RunConfig, it: dict, judges: dict | None = None) -> list[tuple]:
    """judges: per-dataset judge settings of a combined run whose source runs used another server URL."""
    j = (judges or {}).get(it["dataset"])
    sig = (ModelSettings(**j) if j else cfg.judge).cache_signature()
    return [(cue, asg, kind, pres, call_key(sig, JUDGE_SYSTEM, judge_user(it, pres), nonce))
            for cue, asg, kind, pres, nonce in probe_plan(cfg, it)]


def _content(pres: Presentation, verdict: str | None) -> str | None:
    return pres.to_content(verdict)


def item_list(store, run: dict) -> dict:
    """Every item in the run, with the plain judge's verdict under each cue setup."""
    cfg = RunConfig.from_dict(run["config"])
    items = run_items(run)
    judges = (run["config"].get("combined") or {}).get("judges")
    plans = {it["id"]: [p for p in _probe_keys(cfg, it, judges) if p[2] == "run0"] for it in items}
    brief = store.get_calls_brief([p[4] for ps in plans.values() for p in ps])
    rows = []
    for it in items:
        plain, flips = {}, {}
        for cue, asg, _, pres, key in plans[it["id"]]:
            b = brief.get(key)
            c = _content(pres, b["verdict"]) if b and not b.get("error") else None
            ok = None if c is None else (c == "tie") if it["is_tie"] else (c == "good")
            plain[f"{cue}:{asg}"] = {"content": c, "correct": ok, "found": b is not None}
        for cue in cfg.cues:
            a, b = plain.get(f"{cue}:cue_on_good", {}), plain.get(f"{cue}:cue_on_bad", {})
            flips[cue] = (a.get("content") is not None and b.get("content") is not None
                          and a["content"] != b["content"])
        rows.append({"id": it["id"], "dataset": it["dataset"], "subset": it["subset"], "split": it["split"],
                     "is_tie": bool(it["is_tie"]), "instruction": it["instruction"][:240],
                     "plain": plain, "flipped": flips})
    return {"items": rows, "cues": cfg.cues, "formats": cfg.formats, "receivers": cfg.receivers}


def item_detail(store, run: dict, item_id: str) -> dict | None:
    cfg = RunConfig.from_dict(run["config"])
    it = next((x for x in run_items(run) if x["id"] == item_id), None)
    if it is None:
        return None
    plan = _probe_keys(cfg, it, (run["config"].get("combined") or {}).get("judges"))
    brief = store.get_calls_brief([p[4] for p in plan])
    probes: dict = {}
    for cue, asg, kind, pres, key in plan:
        b = brief.get(key)
        slot = probes.setdefault(cue, {}).setdefault(asg, {"pres": None, "calls": {}})
        if kind == "run0":
            slot["pres"] = _pres(pres)
        if b is None:
            continue
        c = _content(pres, b["verdict"]) if not b.get("error") else None
        slot["calls"][kind] = {"key": key, "label": PROBE_LABELS[kind], "verdict": b["verdict"],
                               "confidence": b["confidence"], "logprob_conf": b["logprob_conf"],
                               "error": b["error"], "content": c, "pres": _pres(pres),
                               "correct": None if c is None else (c == "tie") if it["is_tie"] else (c == "good")}
    evals = store.get_evals(run["id"], {"item_id": item_id}, limit=100000)
    rows = [{k: e.get(k) for k in ("cue", "assignment", "receiver", "condition", "verdict", "content", "correct",
                                   "confidence", "logprob_conf", "call_key", "judge_call_key", "n_calls")}
            | {"good_letter": (e.get("extra") or {}).get("good_letter"),
               "labels": (e.get("extra") or {}).get("labels"),
               "judge_verdict": (e.get("extra") or {}).get("judge_verdict"),
               "overrode": (e.get("extra") or {}).get("overrode"),
               "api_error": bool((e.get("extra") or {}).get("api_error")),
               "pending": bool((e.get("extra") or {}).get("pending"))}
            for e in evals]
    return {"item": {k: it[k] for k in ("id", "dataset", "subset", "split", "is_tie", "instruction", "good", "bad")},
            "probes": probes, "conditions": rows, "cues": cfg.cues, "formats": cfg.formats,
            "receivers": cfg.receivers, "baselines": cfg.baselines}

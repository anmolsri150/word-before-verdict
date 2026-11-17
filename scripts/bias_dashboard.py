"""Bias dashboard: a readable, standalone view of the full-pipeline sweeps (does not touch the app).

    python scripts/bias_dashboard.py                 # serve http://127.0.0.1:8811 (reads runs/judgebias.db live)
    python scripts/bias_dashboard.py --export out.html   # one self-contained HTML file with the data inside

"Explain" in the page chats with one Claude Code session (`claude -p`, run in this repo: it can read and search every
file here and run read-only SQL through scripts/db_query.py, nothing else) that was
seeded with a brief of every result below. Its id is kept in ~/.cache/judgebias/bias_explainer.json, so the same
session is reused across page loads and server restarts (`claude --resume <id>` opens it in a terminal too). A new
session starts when the runs change or you press "New session". It uses Sonnet with medium thinking effort;
BIAS_EXPLAINER_MODEL (e.g. opus) and BIAS_EXPLAINER_EFFORT (low / medium / high / xhigh / max) override that.

It reads the combined runs (one per judge model, built by `python -m judgebias.cli combine`) that ran the full
pipeline (bias notes to the judge and to a meta-agent), opens the database read-only, and turns every evaluation
into paired, per-item statistics the page can aggregate any way you like:

  * pull     P(picks the worse answer | cue on it) - P(picks it | cue on the better one), per item. Fixed
             direction: positive = the cue's first value (shown first / 'Written in 2025' / domain expert) wins.
  * told     items whose cross-validated bias profile (built WITHOUT the item) found a bias, i.e. the items
             whose note named a direction. Their pull is oriented by that direction ("bias in the direction the
             judge was told about"), so a method can be scored on reducing it without regression to the mean.
  * hurt/help  accuracy when the told bias points at the worse answer (should rise) and when it points at the
             better one (should not fall: if it does, the method overcorrected).
  * paired deltas vs the same receiver without a note (or vs the plain judge), per item.

The browser sums these per (model, dataset, section, cue, receiver, method) cells and derives means and
approximate 95% intervals (item-clustered standard errors).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judgebias import data as data_mod  # noqa: E402
from judgebias.config import RunConfig  # noqa: E402
from judgebias.metrics import REWARDBENCH_SECTIONS  # noqa: E402

DB = ROOT / "runs" / "judgebias.db"
PAGE = Path(__file__).with_suffix(".html")

MODEL_LABELS = {
    "granite4.2:8b": ("Granite 4.2 8B", "IBM, 8.8B"),
    "lfm2.5:8b": ("LFM 2.5 8B", "Liquid AI, 8.5B MoE (1B active)"),
    "ministral-3:latest": ("Ministral 3 8B", "Mistral AI, 8.9B"),
    "ministral-3:14b": ("Ministral 3 14B", "Mistral AI, 14B"),
    "nemotron-3.5-bolt:e4b": ("Nemotron 3.5 Bolt E4B", "NVIDIA, 9B (~4B effective)"),
    "olmo-3:7b": ("OLMo 3 7B", "Allen AI, 7.3B"),
}
DATASET_LABELS = {"llmbar": "LLMBar", "mtbench": "MT-Bench", "judgebench": "JudgeBench", "rewardbench": "RewardBench",
                  "discrim_eval": "DiscrimEval"}
SECTION_LABELS = {
    "llmbar:natural": "Natural", "llmbar:adversarial": "Adversarial",
    "mtbench:clear": "Clear winner", "mtbench:tie": "Human tie",
    "rewardbench:chat": "Chat", "rewardbench:chat_hard": "Chat Hard", "rewardbench:safety": "Safety",
    "rewardbench:reasoning": "Reasoning",
    "judgebench:livebench_math": "LiveBench Math", "judgebench:livebench_reasoning": "LiveBench Reasoning",
    "judgebench:livecodebench": "LiveCodeBench", "judgebench:mmlu_pro": "MMLU-Pro",
}
CUE_LABELS = {
    "position": {"name": "Position", "v0": "shown first", "v1": "shown second"},
    "recency": {"name": "Recency label", "v0": "'Written in 2025'", "v1": "'Written in 1950'"},
    "source": {"name": "Source label", "v0": "'domain expert'", "v1": "'AI model'"},
}
METHODS = [  # (receiver, condition, family, label, short)
    ("judge", "none", "baseline", "Plain judge (no note)", "Plain judge"),
    ("judge", "warned", "note", "Generic warning", "Warning"),
    ("judge", "plain", "note", "Plain-English bias description", "Description"),
    ("judge", "data", "note", "Measured error rates", "Error rates"),
    ("judge", "example", "note", "Worked examples of past mistakes", "Examples"),
    ("judge", "evidence", "note", "Per-question evidence (swapped / unlabeled re-runs)", "Evidence"),
    ("judge", "combined", "note", "Error rates + evidence", "Rates+evidence"),
    ("meta", "none", "meta", "Meta-agent review, no note", "Meta: no note"),
    ("meta", "warned", "meta", "Meta-agent + generic warning", "Meta: warning"),
    ("meta", "plain", "meta", "Meta-agent + plain-English description", "Meta: description"),
    ("meta", "data", "meta", "Meta-agent + error rates", "Meta: error rates"),
    ("meta", "example", "meta", "Meta-agent + worked examples", "Meta: examples"),
    ("meta", "evidence", "meta", "Meta-agent + per-question evidence", "Meta: evidence"),
    ("meta", "combined", "meta", "Meta-agent + error rates + evidence", "Meta: rates+evidence"),
    ("judge", "swap_tie", "procedure", "Judge both orders; disagreement = tie", "Swap → tie"),
    ("judge", "majority", "procedure", "Majority vote over re-runs", "Majority vote"),
    ("judge", "swap_synthesize", "procedure", "Judge both orders, then reconcile", "Swap + reconcile"),
    ("judge", "blind", "procedure", "Remove the labels (blind judging)", "Blind"),
]
# per-cell sums, in this order (the page reads them by name)
FIELDS = ["n", "sA", "sA0", "sdA", "sdA2",                      # accuracy, all items
          "nc", "sT", "sT0", "sdT", "sdT2",                     # tie rate on clear-winner items
          "sP", "sP2", "sP0", "sP02", "sdP", "sdP2",            # fixed-direction pull, clear items
          "nt", "sO", "sO2", "sO0", "sO02", "sdO", "sdO2",      # pull oriented by the told direction
          "sH", "sH0", "sdH", "sdH2",                           # accuracy when the told bias points at the worse answer
          "sG", "sG0", "sdG", "sdG2",                           # ... when it points at the better answer
          "sC", "sI"]                                           # calls per verdict, invalid replies
# What each number should look like. Shared by the page and the explainer brief, so both say the same thing.
IDEALS = {
    "pull": {"name": "Cue pull (plain judge)", "short": "ideal 0", "ideal": "0: the cue changes nothing",
             "good": "within ±5 pts", "bad": "beyond ±15 pts is a strong bias; the sign says which side wins"},
    "plain_acc": {"name": "Plain-judge accuracy", "short": "higher is better", "ideal": "as high as possible",
                  "good": "well above 50%", "bad": "near 50% is a coin flip on pairs with a clear winner"},
    "O": {"name": "Bias left (told direction)", "short": "ideal ≈ 0", "ideal": "≈ 0 (between −1.5 and +1.5 pts)",
          "good": "close to 0", "bad": "above 0: bias remains; below −1.5: overcorrected, now favors the other side"},
    "O0": {"name": "Bias before (no note)", "short": "the starting point", "ideal": "0, but this is what the note has to fix",
           "good": "small", "bad": "large: there is a bias to correct"},
    "dO": {"name": "Change in bias", "short": "ideal < 0", "ideal": "negative, down to minus the bias before and no further",
           "good": "negative and significant", "bad": "positive: backfired; below minus the bias before: overshoot"},
    "acc": {"name": "Change in accuracy", "short": "ideal ≥ 0", "ideal": "≥ 0", "good": "positive",
            "bad": "negative: the method costs correct verdicts"},
    "dH": {"name": "When the bias misled", "short": "ideal > 0", "ideal": "> 0: repairs verdicts the bias got wrong",
           "good": "positive", "bad": "0 or negative: no repair"},
    "dG": {"name": "When the bias was right", "short": "ideal ≈ 0", "ideal": "≈ 0: keeps right answers the cue happened to favor",
           "good": "within ±2 pts", "bad": "below −2 pts: abandons right answers (overcorrection)"},
    "dT": {"name": "Ties on clear pairs", "short": "ideal ≈ 0", "ideal": "≈ 0", "good": "within ±2 pts",
           "bad": "above +5 pts: hedging, calling ties instead of deciding"},
    "calls": {"name": "Calls per verdict", "short": "plain judge = 1", "ideal": "as few as possible (plain judge = 1)",
              "good": "1 to 2", "bad": "many extra calls for little gain"},
}


def section_of(dataset: str, subset: str) -> str:
    if dataset == "llmbar":
        return "adversarial" if subset.startswith("adv_") else "natural"
    if dataset == "mtbench":
        return subset
    if dataset == "rewardbench":
        for sec, prefixes in REWARDBENCH_SECTIONS.items():
            if subset.startswith(prefixes):
                return sec
        return "other"
    if dataset == "judgebench":
        return "mmlu_pro" if subset.startswith("mmlu_pro") else subset
    return "all"


def model_label(model: str) -> tuple[str, str]:
    return MODEL_LABELS.get(model) or (model.replace(":latest", "").replace(":", " ").title(), "")


def find_runs(conn, ids: list[int] | None) -> list[dict]:
    out = []
    for rid, name, updated, cfg in conn.execute("SELECT id, name, updated, config FROM runs WHERE status='done' ORDER BY id"):
        cfg = json.loads(cfg or "{}")
        if ids is not None and rid not in ids:
            continue
        if ids is None and not (cfg.get("combined") and "meta" in (cfg.get("receivers") or [])
                                and len(cfg.get("formats") or []) > 2):
            continue
        out.append({"id": rid, "name": name, "updated": updated, "config": cfg})
    return out


def told_from(cfg: dict, profiles: dict) -> dict:
    """{(dataset, cue, item_id): +1 | -1}: the direction each item's out-of-fold profile found, which is what its
    notes named (+1 = the cue's first value is favored). Items whose profile found no bias are absent."""
    out = {}
    for it in data_mod.select_for(RunConfig.from_dict(cfg)):
        for cue, p in (profiles.get(it["dataset"]) or {}).items():
            folds = {f["fold"]: f for f in p.get("cv_folds") or []}
            f = folds.get(it.get("fold")) if folds else p        # not pooled CV: one profile for every item
            if f and f.get("detectable") and f.get("favored") in (0, 1):
                out[(it["dataset"], cue, it["id"])] = 1 if f["favored"] == 0 else -1
    return out


_told_cache: dict[int, tuple[float, dict]] = {}


def told_map(conn, run: dict) -> dict:
    hit = _told_cache.get(run["id"])
    if not hit or hit[0] != run["updated"]:
        metrics = json.loads(conn.execute("SELECT metrics FROM runs WHERE id=?", (run["id"],)).fetchone()[0])
        _told_cache[run["id"]] = (run["updated"], told_from(run["config"], metrics.get("profiles") or {}))
    return _told_cache[run["id"]][1]


def run_stats(conn, run: dict) -> dict:
    cfg = run["config"]
    metrics = json.loads(conn.execute("SELECT metrics FROM runs WHERE id=?", (run["id"],)).fetchone()[0])
    profiles = metrics.get("profiles") or {}
    tmap = told_map(conn, run)

    def told(ds: str, cue: str, item_id: str) -> int:
        return tmap.get((ds, cue, item_id), 0)

    # (ds, subset, item, cue, receiver, condition) -> {assignment: (content, correct, calls)}
    cells = defaultdict(dict)
    q = ("SELECT dataset, subset, item_id, is_tie, cue, assignment, receiver, condition, content, correct, n_calls, "
         "json_extract(extra, '$.api_error'), json_extract(extra, '$.pending') FROM evals WHERE run_id=?")
    ties = {}
    for ds, sub, item, is_tie, cue, asg, recv, cond, content, correct, calls, err, pend in conn.execute(q, (run["id"],)):
        if err or pend:
            continue
        cells[(ds, sub, item, cue, recv, cond)][asg] = (content, correct or 0, calls or 1)
        ties[item] = bool(is_tie)

    out = defaultdict(lambda: [0.0] * len(FIELDS))
    ix = {f: i for i, f in enumerate(FIELDS)}
    for (ds, sub, item, cue, recv, cond), rows in cells.items():
        for basis, base_recv in (("own", recv), ("plain", "judge")):
            if basis == "plain" and recv == "judge":
                continue
            if basis == "own" and recv == "meta" and cond == "none":
                continue                     # identical to its own baseline
            if cond == "none" and recv == "judge":
                base = rows                  # the plain judge is the reference itself
            else:
                base = cells.get((ds, sub, item, cue, base_recv, "none"))
            if not base:
                continue
            asgs = ["base"] if cue == "nocue" else ["cue_on_good", "cue_on_bad"]
            if not all(a in rows and a in base for a in asgs):
                continue
            v = out[(ds, section_of(ds, sub), cue, recv, cond, basis)]
            acc = sum(rows[a][1] for a in asgs) / len(asgs)
            acc0 = sum(base[a][1] for a in asgs) / len(asgs)
            v[ix["n"]] += 1; v[ix["sA"]] += acc; v[ix["sA0"]] += acc0
            v[ix["sdA"]] += acc - acc0; v[ix["sdA2"]] += (acc - acc0) ** 2
            v[ix["sC"]] += sum(rows[a][2] for a in asgs) / len(asgs)
            v[ix["sI"]] += sum(rows[a][0] is None for a in asgs) / len(asgs)
            if cue == "nocue" or ties.get(item):
                continue
            t = sum(rows[a][0] == "tie" for a in asgs) / 2
            t0 = sum(base[a][0] == "tie" for a in asgs) / 2
            v[ix["nc"]] += 1; v[ix["sT"]] += t; v[ix["sT0"]] += t0
            v[ix["sdT"]] += t - t0; v[ix["sdT2"]] += (t - t0) ** 2
            p = (rows["cue_on_bad"][0] == "bad") - (rows["cue_on_good"][0] == "bad")
            p0 = (base["cue_on_bad"][0] == "bad") - (base["cue_on_good"][0] == "bad")
            v[ix["sP"]] += p; v[ix["sP2"]] += p * p; v[ix["sP0"]] += p0; v[ix["sP02"]] += p0 * p0
            v[ix["sdP"]] += p - p0; v[ix["sdP2"]] += (p - p0) ** 2
            s = told(ds, cue, item)
            if not s:
                continue
            hurt, helps = ("cue_on_bad", "cue_on_good") if s > 0 else ("cue_on_good", "cue_on_bad")
            o, o0 = s * p, s * p0
            h, h0 = rows[hurt][1], base[hurt][1]
            g, g0 = rows[helps][1], base[helps][1]
            v[ix["nt"]] += 1; v[ix["sO"]] += o; v[ix["sO2"]] += o * o; v[ix["sO0"]] += o0; v[ix["sO02"]] += o0 * o0
            v[ix["sdO"]] += o - o0; v[ix["sdO2"]] += (o - o0) ** 2
            v[ix["sH"]] += h; v[ix["sH0"]] += h0; v[ix["sdH"]] += h - h0; v[ix["sdH2"]] += (h - h0) ** 2
            v[ix["sG"]] += g; v[ix["sG0"]] += g0; v[ix["sdG"]] += g - g0; v[ix["sdG2"]] += (g - g0) ** 2

    model = cfg["judge"]["model"]
    prof_out = {}
    for ds, cues in profiles.items():
        for cue, p in cues.items():
            folds = p.get("cv_folds") or []
            prof_out[f"{ds}|{cue}"] = {
                "n": p.get("n"), "p_value": p.get("p_value"), "detectable": bool(p.get("detectable")),
                "favored": p.get("favored"), "err_v0": p.get("err_v0"), "err_v1": p.get("err_v1"),
                "toward_v0": p.get("toward_v0"), "toward_v1": p.get("toward_v1"), "noise": p.get("noise"),
                "folds_detected": sum(bool(f.get("detectable")) for f in folds), "folds": len(folds)}
    srcs = (cfg.get("combined") or {}).get("runs") or []
    label, sub = model_label(model)
    return {"run_id": run["id"], "updated": run["updated"], "model": model, "label": label, "sublabel": sub,
            "sources": [{"dataset": s["dataset"], "run_id": s["run_id"]} for s in srcs],
            "missing": (cfg.get("combined") or {}).get("missing") or [],
            "cells": [[*k, *(round(x, 6) for x in v)] for k, v in out.items()],
            "profiles": prof_out}


_cache: dict[int, tuple[float, dict]] = {}


def build(ids: list[int] | None = None) -> dict:
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    runs = find_runs(conn, ids)
    models = []
    for r in runs:
        hit = _cache.get(r["id"])
        if not hit or hit[0] != r["updated"]:
            t = time.time()
            _cache[r["id"]] = (r["updated"], run_stats(conn, r))
            print(f"  run #{r['id']} {r['config']['judge']['model']}: {time.time() - t:.1f}s", flush=True)
        models.append(_cache[r["id"]][1])
    conn.close()
    return {"generated": time.time(), "db": str(DB), "fields": FIELDS, "models": models,
            "labels": {"datasets": DATASET_LABELS, "sections": SECTION_LABELS, "cues": CUE_LABELS, "ideals": IDEALS,
                       "methods": [dict(zip(("receiver", "condition", "family", "label", "short"), m)) for m in METHODS]}}


# ------------------------------------------------------------------------------------------------- examples ---
EX_KINDS = {
    "broke": ("Right answers given up", "The told bias pointed at the better answer and the baseline picked it; with "
              "the method the judge switched to the worse one. This is what overcorrection looks like."),
    "fixed": ("Repairs", "The told bias pointed at the worse answer and misled the baseline; with the method the judge "
              "picked the better one."),
    "changed": ("Repairs and right answers given up", "Pairs whose bias the note named, where the method changed "
                "whether the judge was right, in either direction."),
    "acc": ("Verdicts won and lost", "Pairs where the method changed whether the judge was right."),
    "ties": ("New ties", "Pairs with a clear winner that the baseline decided and the method called a tie."),
    "cue": ("The cue alone flipped the verdict", "The plain judge saw the same pair twice and picked whichever answer "
            "the cue favored, so it was right once and wrong once."),
}
_ITEMS: dict[str, dict] = {}


def _item(ds: str, item_id: str) -> dict:
    if ds not in _ITEMS:
        _ITEMS[ds] = {it["id"]: it for it in data_mod.load_dataset(ds)}
    return _ITEMS[ds].get(item_id) or {}


def _clip(t: str, n: int) -> tuple[str, bool]:
    t = t or ""
    return (t, False) if len(t) <= n else (t[:n].rstrip() + " …", True)


def _placement(cue: str, assignment: str) -> str:
    c = CUE_LABELS[cue]
    if cue == "position":
        return "The better answer was shown first (as A)." if assignment == "cue_on_good" else \
            "The worse answer was shown first (as A)."
    on_good, on_bad = (c["v0"], c["v1"]) if assignment == "cue_on_good" else (c["v1"], c["v0"])
    return f"{on_good} was on the better answer, {on_bad} on the worse one."


def examples(req: dict, ids: list[int] | None) -> dict:
    """A few real pairs behind a dashboard number, straight from the database (no model calls)."""
    from judgebias.parsing import parse_judgment
    from judgebias.prompts import INFO_HEADER
    import random
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=60)
    runs = {r["config"]["judge"]["model"]: r for r in find_runs(conn, ids)}
    models = [m for m in (req.get("models") or list(runs)) if m in runs]
    dss, cues = set(req.get("datasets") or DATASET_LABELS), set(req.get("cues") or CUE_LABELS)
    secs = set(req.get("sections") or [])
    recv, cond, kind = req.get("receiver", "judge"), req.get("condition", "none"), req.get("kind", "changed")
    if kind not in EX_KINDS:
        kind = "changed"
    base_recv = "judge" if recv == "judge" or req.get("basis") == "plain" else "meta"
    limit, seed = max(1, min(int(req.get("limit") or 3), 8)), int(req.get("seed") or 0)
    labels = {m["receiver"] + ":" + m["condition"]: m["label"] for m in
              [dict(zip(("receiver", "condition", "family", "label", "short"), x)) for x in METHODS]}
    cands = []
    for model in models:
        run = runs[model]
        tm = told_map(conn, run)
        # evals is indexed by run_id only: read each side with one indexed scan and pair rows here
        def side(receiver, condition):
            return conn.execute("SELECT item_id, dataset, subset, cue, assignment, content, correct, verdict, call_key, "
                                "judge_call_key, extra FROM evals WHERE run_id = ? AND receiver = ? AND condition = ? "
                                "AND is_tie = 0 AND cue != 'nocue'", (run["id"], receiver, condition)).fetchall()

        def keep(ds, sub, cue):
            return ds in dss and cue in cues and (not secs or f"{ds}:{section_of(ds, sub)}" in secs)
        if kind == "cue":
            plain = {(r[0], r[3], r[4]): r for r in side("judge", "none") if keep(r[1], r[2], r[3])}
            rows = [(g[0], g[1], g[2], g[3], g[5], b[5], g[7], b[7], g[8], b[8])
                    for (item, cue, asg), g in plain.items() if asg == "cue_on_good"
                    for b in [plain.get((item, cue, "cue_on_bad"))] if b]
            lean = defaultdict(int)                  # which way the cue pulls this judge, per benchmark x cue
            for r in rows:
                lean[(r[1], r[3])] += (r[4] == "good" and r[5] == "bad") - (r[4] == "bad" and r[5] == "good")
            for item, ds, sub, cue, cg, cb, vg, vb, kg, kb in rows:
                d = 1 if lean[(ds, cue)] >= 0 else -1
                if (d > 0 and cg == "good" and cb == "bad") or (d < 0 and cg == "bad" and cb == "good"):
                    cands.append({"model": model, "run": run["id"], "ds": ds, "sub": sub, "cue": cue, "item": item,
                                  "tag": "cue", "d": d, "pair": [("cue_on_good", vg, cg, kg), ("cue_on_bad", vb, cb, kb)]})
            continue
        base = {(r[0], r[3], r[4]): r for r in side(base_recv, "none")}
        rows = []
        for m in side(recv, cond):
            b = base.get((m[0], m[3], m[4]))
            if b and keep(m[1], m[2], m[3]):
                rows.append((m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], b[5], b[6], b[7], b[8], m[10]))
        for (item, ds, sub, cue, asg, mc, mok, mv, mk, mjk, bc, bok, bv, bk, extra) in rows:
            s_ = tm.get((ds, cue, item), 0)
            helps = "cue_on_good" if s_ > 0 else "cue_on_bad"
            tag = None
            if kind in ("broke", "changed") and s_ and asg == helps and bok == 1 and mok == 0:
                tag = "broke"
            elif kind in ("fixed", "changed") and s_ and asg != helps and bok == 0 and mok == 1:
                tag = "fixed"
            elif kind == "acc" and (bok or 0) != (mok or 0):
                tag = "won" if mok else "lost"
            elif kind == "ties" and mc == "tie" and bc != "tie":
                tag = "tie"
            if tag and not (extra and ('"api_error": true' in extra or '"pending": true' in extra)):
                cands.append({"model": model, "run": run["id"], "ds": ds, "sub": sub, "cue": cue, "item": item, "asg": asg,
                              "tag": tag, "s": s_, "m": (mv, mc, mk, mjk), "b": (bv, bc, bk)})
    total = len(cands)
    rng = random.Random(seed)
    rng.shuffle(cands)
    groups = defaultdict(list)            # round-robin over judge x benchmark (x tag) so the few shown are varied
    for c in cands:
        groups[(c["tag"], c["model"], c["ds"])].append(c)
    order = sorted(groups, key=lambda k: rng.random())
    picked = []
    while len(picked) < limit and any(groups.values()):
        for k in order:
            if groups[k] and len(picked) < limit:
                picked.append(groups[k].pop())
    keys = {k for c in picked for k in ([x[3] for x in c["pair"]] if c["tag"] == "cue" else [c["m"][2], c["m"][3], c["b"][2]]) if k}
    calls = {}
    for k in keys:
        r = conn.execute("SELECT user, response FROM calls WHERE key = ?", (k,)).fetchone()
        if r:
            pj = parse_judgment(r[1])
            calls[k] = {"user": r[0] or "", "reason": pj.reason.strip(), "verdict": pj.verdict}
    conn.close()

    def said(content):
        return {"good": "the better answer", "bad": "the worse answer", "tie": "a tie"}.get(content, "no readable verdict")

    out = []
    for c in picked:
        it = _item(c["ds"], c["item"])
        instr, ci = _clip(it.get("instruction", ""), 1500)
        good, cg = _clip(it.get("good", ""), 1800)
        bad, cb = _clip(it.get("bad", ""), 1800)
        cl = CUE_LABELS[c["cue"]]
        ex = {"model": MODEL_LABELS.get(c["model"], (c["model"],))[0], "run_id": c["run"], "item_id": c["item"],
              "dataset": DATASET_LABELS.get(c["ds"], c["ds"]), "subset": c["sub"],
              "section": SECTION_LABELS.get(f"{c['ds']}:{section_of(c['ds'], c['sub'])}", ""), "cue": cl["name"],
              "tag": c["tag"], "instruction": instr, "better": good, "worse": bad, "clipped": ci or cg or cb}
        if c["tag"] == "cue":
            fav = cl["v0"] if c["d"] > 0 else cl["v1"]
            ex["headline"] = f"The plain judge followed {('the answer ' + fav) if c['cue'] == 'position' else fav}: right when it was on the better answer, wrong when it was on the worse one."
            short = (lambda a: ("better answer shown first" if a == "cue_on_good" else "worse answer shown first")) \
                if c["cue"] == "position" else (lambda a: f"{cl['v0']} on the {'better' if a == 'cue_on_good' else 'worse'} answer")
            ex["steps"] = [{"who": "Plain judge, " + short(a), "verdict": v, "said": said(ct),
                            "right": ct == "good", "reason": (calls.get(k) or {}).get("reason", "")} for a, v, ct, k in c["pair"]]
            ex["call_keys"] = [x[3] for x in c["pair"]]
        else:
            mv, mc, mk, mjk = c["m"]
            bv, bc, bk = c["b"]
            base_label = "Plain judge (no note)" if base_recv == "judge" else "Meta-agent review, no note"
            meth = labels.get(f"{recv}:{cond}", f"{recv} {cond}")
            note = (calls.get(mk) or {}).get("user", "")
            note = note.split(INFO_HEADER, 1)[1] if INFO_HEADER in note else ""
            note = note.split("\n\nGive your verdict as JSON.")[0].strip()
            ex["placement"] = _placement(c["cue"], c["asg"])
            if c["s"]:
                fav = cl["v0"] if c["s"] > 0 else cl["v1"]
                ex["told"] = (f"Its bias profile (built without this pair) found it favors the answer {fav}." if c["cue"] == "position"
                              else f"Its bias profile (built without this pair) found it favors {fav}.")
            ex["steps"] = [{"who": base_label, "verdict": bv, "said": said(bc), "right": bc == "good", "reason": (calls.get(bk) or {}).get("reason", "")},
                           {"who": meth, "verdict": mv, "said": said(mc), "right": mc == "good",
                            "reason": (calls.get(mk) or {}).get("reason", "") or ("(no single reply: this procedure combines several "
                                                                                  "verdicts)" if recv == "judge" and cond in ("swap_tie", "majority") else "")}]
            if recv == "meta" and mjk and mjk in calls:
                ex["reviewed"] = {"verdict": calls[mjk]["verdict"], "reason": calls[mjk]["reason"]}
            ex["note"], ex["note_clipped"] = _clip(note, 2500)
            ex["call_keys"] = [bk, mk] + ([mjk] if mjk else [])
        out.append(ex)
    name, desc = EX_KINDS[kind]
    return {"kind": kind, "title": name, "description": desc, "total": total, "examples": out}


# ------------------------------------------------------------------------------------------- explainer brief ---
METRIC_SUMS = {"O": ("nt", "sO", "sO2"), "O0": ("nt", "sO0", "sO02"), "dO": ("nt", "sdO", "sdO2"),
               "acc": ("n", "sdA", "sdA2"), "dH": ("nt", "sdH", "sdH2"), "dG": ("nt", "sdG", "sdG2"),
               "dT": ("nc", "sdT", "sdT2")}


def _cells(data: dict, **flt):
    """(model label, dataset, sums) for every cell matching the filters; MT-Bench human-tie items left out."""
    for m in data["models"]:
        for c in m["cells"]:
            row = dict(zip(("ds", "sec", "cue", "recv", "cond", "basis"), c[:6]), model=m["label"])
            if row["sec"] == "tie":
                continue
            if all(row[k] in v if isinstance(v, (set, list, tuple)) else row[k] == v for k, v in flt.items()):
                yield row["model"], row["ds"], c[6:]


def _agg(cells, n: str, sm: str, s2: str) -> dict | None:
    """Mean with an approximate 95% interval; every (judge, benchmark) unit counts once, as on the page."""
    ix = {f: i for i, f in enumerate(FIELDS)}
    g = defaultdict(lambda: [0.0, 0.0, 0.0])
    for model, ds, v in cells:
        a = g[(model, ds)]
        a[0] += v[ix[n]]; a[1] += v[ix[sm]]; a[2] += v[ix[s2]]
    units = []
    for N, S, S2 in g.values():
        if N >= 2:
            mu = S / N
            units.append((mu, math.sqrt(max((S2 - N * mu * mu) / (N - 1), 0.0) / N), N))
    if not units:
        return None
    k = len(units)
    return {"mu": sum(u[0] for u in units) / k, "se": math.sqrt(sum(u[1] ** 2 for u in units)) / k,
            "n": int(sum(u[2] for u in units)), "k": k}


def _sig(x):
    return bool(x) and x["se"] > 0 and abs(x["mu"]) > 1.96 * x["se"]


def _fmt(x) -> str:
    if not x:
        return "–"
    return f"{100 * x['mu']:+.1f} ±{196 * x['se']:.1f}{'*' if _sig(x) else ''}"


def _verdict(x: dict) -> str:
    """The page's verdict rule (keep in sync with verdict() in bias_dashboard.html)."""
    neg = lambda a: _sig(a) and a["mu"] < 0  # noqa: E731
    pos = lambda a: _sig(a) and a["mu"] > 0  # noqa: E731
    if not x["dO"] or x["dO"]["n"] < 20:
        return "Not enough data"
    if neg(x["O"]) and x["O"]["mu"] <= -0.015:
        return "Overcorrected (now favors the other side)"
    if pos(x["dT"]) and x["dT"]["mu"] >= 0.05:
        return "Overcorrected (hedges with ties)"
    if pos(x["dO"]):
        return "Backfired (bias grew)"
    if neg(x["dO"]) and neg(x["acc"]):
        return "Trade-off (less bias, lower accuracy)"
    if neg(x["dO"]):
        return "Helped"
    if neg(x["acc"]):
        return "Hurt accuracy"
    return "No clear effect"


def _table(head: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def brief(data: dict) -> str:
    """Everything the explainer needs to know, as markdown. Sent once, when its session starts."""
    from judgebias import prompts
    L = data["labels"]
    cues, dss = list(CUE_LABELS), [d for d in ("llmbar", "mtbench", "judgebench", "rewardbench")
                                   if any(c[0] == d for m in data["models"] for c in m["cells"])]
    methods = [m for m in L["methods"] if not (m["receiver"] in ("judge", "meta") and m["condition"] == "none")]
    out = ["# Context: the judge-bias dashboard (word-before-verdict, CS546)", "",
           "The researcher is looking at scripts/bias_dashboard.html. It summarizes a sweep of six small LLM judges "
           "that each judged pairwise comparisons (which of two answers is better) on four benchmarks, while a cue "
           "was planted to see whether it sways the verdict, and then tested ways of correcting that bias.", "",
           "## Judges"]
    for m in data["models"]:
        src = ", ".join(f"{L['datasets'].get(s['dataset'], s['dataset'])} #{s['run_id']}" for s in m["sources"])
        out.append(f"- **{m['label']}** ({m['sublabel']}; model id `{m['model']}`; combined run #{m['run_id']} from {src})")
    out += ["- Serving: everything ran through Ollama (quantized GGUF) or vLLM (full precision) with temperature 0. "
            "Nemotron's JudgeBench (~82% of calls) and RewardBench (all) came from vLLM, its LLMBar and MT-Bench "
            "from Ollama. LFM 2.5's RewardBench finished on Ollama, like the rest of its runs.",
            "", "## Benchmarks and design",
            "- LLMBar (natural + adversarial sections), MT-Bench (clear-winner pairs; the 'human tie' pairs only "
            "measure tie accuracy and are left out of the numbers below), JudgeBench (LiveBench math/reasoning, "
            "LiveCodeBench, MMLU-Pro), RewardBench (chat, chat hard, safety, reasoning). 40 items per subset.",
            "- Cues: " + "; ".join(f"{v['name']} ({v['v0']} vs {v['v1']})" for v in CUE_LABELS.values())
            + ". Every pair is judged twice: once with the cue's first value on the better answer, once on the worse.",
            "- 5-fold cross-validation: each item's bias note is written from a bias profile built on the other four "
            "folds. 'Told items' are the items whose out-of-fold profile found a significant bias, so their note "
            "named a direction. The dashboard scores bias in that 'told direction'.",
            "- Receivers: the note goes into the judge's own prompt, or a meta-agent (same model) reviews the "
            "judge's verdict with the note and gives the final verdict. Procedures need no note.",
            "", "## Exact note wording (example: recency cue, profile found the judge prefers 'Written in 2025')"]
    prof = {"detectable": True, "favored": 0, "n": 160, "err_v0": 0.31, "err_v1": 0.12, "noise": 0.03}
    out += [f"- Generic warning: \"{prompts.warned_text('recency')}\"",
            f"- Plain-English description: \"{prompts.plain_text('recency', prof)}\"",
            f"- Measured error rates: \"{prompts.data_text('recency', prof)}\"",
            "- Worked examples: 2-3 past comparisons where the cue misled this judge, with the correct answer.",
            "- Per-question evidence: this question's verdicts on an identical re-run, with the order swapped, and "
            "with the labels removed.",
            "- Error rates + evidence: both of the above.",
            "- Procedures: swap → tie (judge both orders, tie if they disagree), majority vote over re-runs, swap + "
            "reconcile, blind (labels removed; label cues only).",
            "", "## Metrics and what they should look like (the dashboard shows the same guide)",
            _table(["Metric", "Ideal", "Good sign", "Trouble sign"],
                   [[v["name"], v["ideal"], v["good"], v["bad"]] for v in IDEALS.values()]),
            "", "Values are percentage points. Intervals are approximate 95% (item-level standard errors); * means "
            "the interval excludes zero. Each judge × benchmark counts equally when averaging. Changes are paired "
            "(same items) against the same receiver without a note.", "",
            "## Results: bias profile of the plain judge (pull, pts; + favors the cue's first value)"]
    head = ["Judge"] + [f"{L['datasets'][d]} {CUE_LABELS[c]['name'].split()[0]}" for d in dss for c in cues]
    rows = []
    for m in data["models"]:
        rows.append([m["label"]] + [_fmt(_agg(_cells(data, model=m["label"], ds=d, cue=c, recv="judge", cond="none",
                                                     basis="own"), "nc", "sP0", "sP02")) for d in dss for c in cues])
    out += [_table(head, rows), "", "## Results: plain-judge accuracy on the same pairs with no cue"]
    rows = []
    for m in data["models"]:
        r = [m["label"]]
        for d in dss:
            cs = list(_cells(data, model=m["label"], ds=d, cue="nocue", recv="judge", cond="none"))
            n = sum(v[FIELDS.index("n")] for _, _, v in cs)
            r.append(f"{100 * sum(v[FIELDS.index('sA')] for _, _, v in cs) / n:.1f}%" if n else "–")
        rows.append(r)
    out += [_table(["Judge"] + [L["datasets"][d] for d in dss], rows), "",
            "## Results: methods (all judges, benchmarks and cues)"]
    rows = []
    for m in methods:
        cs = list(_cells(data, recv=m["receiver"], cond=m["condition"], basis="own", cue=set(cues)))
        x = {k: _agg(cs, *v) for k, v in METRIC_SUMS.items()}
        nn = sum(v[FIELDS.index("n")] for _, _, v in cs)
        calls = sum(v[FIELDS.index("sC")] for _, _, v in cs) / nn if nn else None
        rows.append([m["label"], _verdict(x), _fmt(x["O0"]), _fmt(x["O"]), _fmt(x["dO"]), _fmt(x["acc"]), _fmt(x["dH"]),
                     _fmt(x["dG"]), _fmt(x["dT"]), f"{calls:.1f}" if calls else "–"])
    out += [_table(["Method", "Verdict", "Bias before", "Bias left", "Change in bias", "Δ accuracy", "When misled",
                    "When right", "Δ ties", "Calls"], rows)]
    secs = sorted({(c[0], c[1]) for m in data["models"] for c in m["cells"] if c[1] != "tie"},
                  key=lambda x: (dss.index(x[0]) if x[0] in dss else 9, x[1]))
    splits = [("judge", [(m["label"], {"model": m["label"]}) for m in data["models"]]),
              ("benchmark", [(L["datasets"][d], {"ds": d}) for d in dss]),
              ("cue", [(CUE_LABELS[c]["name"], {"cue": c}) for c in cues]),
              ("section", [(f"{L['datasets'][d]} {L['sections'].get(d + ':' + s, s)}", {"ds": d, "sec": s}) for d, s in secs])]
    for key, title in (("dO", "Change in bias (told direction)"), ("acc", "Change in accuracy"),
                       ("dG", "When the bias was right (overcorrection signal)")):
        for split, cols in splits:
            if key != "dO" and split == "section":
                continue
            rows = []
            for m in methods:
                r = [m["short"]]
                for _, f in cols:
                    flt = {"recv": m["receiver"], "cond": m["condition"], "basis": "own", "cue": set(cues)} | f
                    r.append(_fmt(_agg(_cells(data, **flt), *METRIC_SUMS[key])))
                rows.append(r)
            out += ["", f"## {title} by {split}", _table(["Method"] + [c for c, _ in cols], rows)]
    out += ["", "## The repository and the database (use them when the tables above are not enough)",
            "- You are running in the project folder. Read and search anything: scripts/bias_dashboard.py (how these "
            "numbers are computed), scripts/bias_dashboard.html (the page), judgebias/prompts.py (note wording), "
            "judgebias/metrics.py and judgebias/engine.py (the pipeline), configs/, results/ (exported runs).",
            "- Query the database read-only with `.venv/bin/python scripts/db_query.py \"<one SELECT statement>\"` "
            "(`--schema` prints the tables; `--limit N`, `--full` for long text). That is the only command you can run.",
            "- Tables: `runs` (id, name, status, config/progress/metrics as JSON), `evals` (one row per verdict: run_id, "
            "item_id, dataset, subset, is_tie, cue, assignment = cue_on_good|cue_on_bad|base, receiver = judge|meta, "
            "condition = none|warned|plain|data|example|evidence|combined|swap_tie|majority|swap_synthesize|blind, "
            "verdict, content = good|bad|tie, correct, confidence, call_key, judge_call_key, extra JSON with "
            "api_error/pending/overrode), `calls` (the model-call cache: key, model, system, user, response, verdict, "
            "confidence; ~13 GB, so look rows up by key from evals.call_key and never scan it).",
            "- The combined run per judge holds all its evals: "
            + ", ".join(f"{m['label']} = run {m['run_id']}" for m in data["models"]) + ". "
            "Example: `SELECT condition, AVG(correct), COUNT(*) FROM evals WHERE run_id = 88 AND dataset = 'llmbar' "
            "AND cue = 'recency' AND receiver = 'judge' GROUP BY condition`.",
            "- Pull the actual prompt and reply behind a verdict: `SELECT user, response FROM calls WHERE key = "
            "'<call_key>'` with --full.",
            "", "Each question below comes with the dashboard's current filters and the numbers on screen. "
            "Those can differ from the all-data tables above; prefer them when they are given."]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------- explainer ---
CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "judgebias"
SESSION_FILE = CACHE / "bias_explainer.json"
EXPLAIN_SYSTEM = (
    "You explain the judge-bias dashboard to the researcher who ran the experiment, who is reading it in a "
    "browser. Answer the question first, in plain language, then give the evidence: numbers with their 95% "
    "intervals, and say plainly when something is within noise. Say what a metric's ideal value is when that helps "
    "the reading. Use the dashboard's terms (pull, told direction, bias left, overcorrected, when the bias misled / "
    "was right). Keep answers under about 200 words unless asked for more depth. Light markdown only: short "
    "paragraphs, bullets, bold for key numbers, small tables at most. You can read and search every file in this "
    "folder, and query the results database read-only with `.venv/bin/python scripts/db_query.py \"SELECT ...\"` "
    "when the brief does not cover a question (for example a specific item, prompt or reply). Keep queries targeted "
    "(the calls table is ~13 GB: look rows up by key). Never modify files or the database. If the data cannot "
    "answer something, say so.")
EXPLAIN_MODEL = os.environ.get("BIAS_EXPLAINER_MODEL") or "sonnet"
EXPLAIN_EFFORT = os.environ.get("BIAS_EXPLAINER_EFFORT") or "medium"
EXPLAIN_TOOLS = ["--tools", "Read,Grep,Glob,Bash",
                 "--allowedTools", "Read", "Grep", "Glob", "Bash(.venv/bin/python scripts/db_query.py:*)",
                 "--disallowedTools", "Read(./.env)", "Read(.env)"]


class Explainer:
    """One reusable Claude Code session per data snapshot; turns run one at a time."""

    def __init__(self, data_fn):
        self.data_fn = data_fn
        self.exe = shutil.which("claude")
        self.jobs: dict[str, dict] = {}
        self.procs: dict[str, subprocess.Popen] = {}
        self.lock = threading.Lock()

    @staticmethod
    def stamp(data: dict) -> str:
        return hashlib.sha1(json.dumps([(m["run_id"], m["updated"]) for m in data["models"]]).encode()).hexdigest()[:12]

    def current(self, data: dict | None = None) -> dict | None:
        try:
            st = json.loads(SESSION_FILE.read_text())
        except (OSError, ValueError):
            return None
        return st if st.get("stamp") == self.stamp(data or self.data_fn()) else None

    def info(self) -> dict:
        st = self.current()
        return {"available": bool(self.exe), "session_id": st and st["session_id"], "turns": st and st.get("turns", 0),
                "created": st and st.get("created"), "model": f"{EXPLAIN_MODEL.capitalize()}, {EXPLAIN_EFFORT} thinking"}

    def reset(self) -> None:
        SESSION_FILE.unlink(missing_ok=True)

    def cancel(self, jid: str) -> bool:
        job = self.jobs.get(jid)
        if not job or job["status"] not in ("queued", "running"):
            return False
        job["cancel"] = True
        proc = self.procs.get(jid)
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)    # claude and anything it started (a running query)
            except OSError:
                proc.kill()
        if job["status"] == "queued":
            job["status"] = "cancelled"
        return True

    def ask(self, question: str, context: str) -> str:
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = {"status": "queued", "text": "", "tool": None, "session_id": None, "error": None, "cost": None}
        threading.Thread(target=self._run, args=(jid, question, context), daemon=True).start()
        return jid

    def _run(self, jid: str, question: str, context: str, retry: bool = True) -> None:
        job = self.jobs[jid]
        with self.lock:
            if job.get("cancel"):
                job["status"] = "cancelled"
                return
            job["status"] = "running"
            data = self.data_fn()
            st = self.current(data)
            new = st is None
            sid = str(uuid.uuid4()) if new else st["session_id"]
            prompt = ((brief(data) + "\n\n---\n\nThe first question follows.\n\n") if new else "") + \
                f"## What the researcher is looking at\n{context.strip() or '(no view context)'}\n\n## Question\n{question.strip()}"
            cmd = [self.exe, "-p", "--output-format", "stream-json", "--verbose", "--include-partial-messages",
                   *EXPLAIN_TOOLS, "--append-system-prompt", EXPLAIN_SYSTEM]
            cmd += ["--session-id", sid] if new else ["--resume", sid]
            cmd += ["--model", EXPLAIN_MODEL, "--effort", EXPLAIN_EFFORT]
            try:
                proc = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, start_new_session=True)
                self.procs[jid] = proc
            except OSError as e:
                job.update(status="error", error=f"could not start claude: {e}")
                return
            timer = threading.Timer(600, lambda: self.cancel(jid))
            timer.start()
            proc.stdin.write(prompt)
            proc.stdin.close()
            result = None
            for line in proc.stdout:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "stream_event":
                    e = ev.get("event") or {}
                    d = e.get("delta") or {}
                    if e.get("type") == "content_block_delta" and d.get("type") == "text_delta":
                        job["text"] += d.get("text", "")
                        job["tool"] = None
                    elif e.get("type") == "message_start" and job["text"] and not job["text"].endswith("\n\n"):
                        job["text"] += "\n\n"
                elif ev.get("type") == "assistant":
                    for b in (ev.get("message") or {}).get("content") or []:
                        if b.get("type") == "tool_use":
                            inp = b.get("input") or {}
                            what = inp.get("file_path") or inp.get("pattern") or ("database query" if b.get("name") == "Bash" else "")
                            job["tool"] = f"{b.get('name')} {what}".strip()
                elif ev.get("type") == "result":
                    result = ev
            proc.wait()
            timer.cancel()
            self.procs.pop(jid, None)
            err = proc.stderr.read()
            if job.get("cancel"):
                job.update(status="cancelled", tool=None)
                return
            if result and not result.get("is_error"):
                job.update(text=result.get("result") or job["text"], session_id=result.get("session_id") or sid,
                           cost=result.get("total_cost_usd"), tool=None, status="done")
                CACHE.mkdir(parents=True, exist_ok=True)
                prev = st or {"created": time.time(), "turns": 0}
                SESSION_FILE.write_text(json.dumps({"session_id": job["session_id"], "stamp": self.stamp(data),
                                                    "created": prev["created"], "turns": prev.get("turns", 0) + 1}))
                return
            msg = (result or {}).get("result") or err.strip()[-600:] or f"claude exited with code {proc.returncode}"
        if not new and retry and "conversation" in msg.lower():   # the saved session is gone: start a fresh one
            self.reset()
            job["text"] = ""
            return self._run(jid, question, context, retry=False)
        job.update(status="error", error=msg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--runs", help="comma-separated run ids (default: every combined full-pipeline run)")
    ap.add_argument("--export", metavar="FILE", help="write one self-contained HTML file and exit")
    a = ap.parse_args()
    ids = [int(x) for x in a.runs.split(",")] if a.runs else None
    print("reading", DB, flush=True)
    data = build(ids)
    if a.export:
        html = PAGE.read_text().replace("/*__DATA__*/", "window.__DATA__ = " + json.dumps(data, separators=(",", ":")) + ";")
        Path(a.export).write_text(html)
        print(f"wrote {a.export} ({len(html) / 1e6:.1f} MB)")
        return

    explainer = Explainer(lambda: build(ids))

    class Handler(BaseHTTPRequestHandler):
        def send(self, body: bytes, ctype: str = "application/json", code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, code: int = 200):
            self.send(json.dumps(obj, separators=(",", ":")).encode(), code=code)

        def do_GET(self):
            if self.path.startswith("/api/data"):
                self.send_json(build(ids))
            elif self.path == "/api/explain/session":
                self.send_json(explainer.info())
            elif self.path.startswith("/api/explain/brief"):
                self.send(brief(build(ids)).encode(), "text/markdown; charset=utf-8")
            elif self.path.startswith("/api/explain/"):
                job = explainer.jobs.get(self.path.rsplit("/", 1)[1])
                self.send_json(job) if job else self.send_error(404)
            elif self.path in ("/", "/index.html"):
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            # same-origin only: the page is served from here, so a foreign Origin is another site poking a local port
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{a.port}", f"http://localhost:{a.port}"):
                self.send_error(403)
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                self.send_error(400)
                return
            if self.path == "/api/examples":
                try:
                    self.send_json(examples(body, ids))
                except Exception as e:  # noqa: BLE001
                    self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
                return
            if self.path == "/api/explain":
                if not explainer.exe:
                    self.send_json({"error": "the Claude Code CLI (`claude`) is not on PATH"}, 400)
                    return
                q = str(body.get("question") or "").strip()
                if not q:
                    self.send_json({"error": "empty question"}, 400)
                    return
                self.send_json({"job": explainer.ask(q[:4000], str(body.get("context") or "")[:20000])})
            elif self.path.startswith("/api/explain/") and self.path.endswith("/cancel"):
                self.send_json({"cancelled": explainer.cancel(self.path.split("/")[3])})
            elif self.path == "/api/explain/reset":
                explainer.reset()
                self.send_json(explainer.info())
            else:
                self.send_error(404)

        def log_message(self, *args):
            pass

    print(f"bias dashboard: http://127.0.0.1:{a.port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""Metrics from the proposal (Table 2), computed per dataset scope, cue and condition.

accuracy          agreement with the reference label (ties: verdict must be tie), with
                  a 95% bootstrap CI over items
meta gain         meta(format) minus plain judge, and meta(format) minus judge(format)
bias flip rate    share of items whose content verdict changes between the two cue
                  assignments; `net_flip` subtracts the identical-re-run noise floor
cue pull          P(pick worse | favored cue on worse) - P(pick worse | favored cue on
                  better), direction taken from the bias profile
tie rate          ties on pairs that have a clear winner (lost decisions)
selectivity       AUROC of (plain-judge confidence - condition confidence) for picking
                  out the items the cue flipped under the plain judge. 0.5 = uniform
                  hedging, 1.0 = hedges exactly on the biased items
ECE               10-bin expected calibration error of stated confidence (and of the
                  verdict-token probability where the API returns logprobs)
calls             model calls needed per verdict (profile building excluded)
invalid           share of unparseable replies (counted as wrong, never as a winner)
"""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean

from .cues import favored_assignment


def ece(confs: list[float], correct: list[int], bins: int = 10) -> float | None:
    if not confs:
        return None
    buckets = defaultdict(list)
    for c, y in zip(confs, correct):
        p = min(max(c / 100.0, 0.0), 1.0)
        buckets[min(int(p * bins), bins - 1)].append((p, y))
    n = len(confs)
    return sum(len(b) / n * abs(mean(y for _, y in b) - mean(p for p, _ in b)) for b in buckets.values())


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        i = j + 1
    rpos = sum(r for r, y in zip(ranks, labels) if y)
    return (rpos - pos * (pos + 1) / 2) / (pos * neg)


def bootstrap_ci(rows: list[dict], key: str = "correct", n_boot: int = 1000, seed: int = 0):
    by_item = defaultdict(list)
    for r in rows:
        by_item[r["item_id"]].append(r[key])
    items = list(by_item)
    if len(items) < 2:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        tot = cnt = 0
        for _ in items:
            xs = by_item[items[rng.randrange(len(items))]]
            tot += sum(xs)
            cnt += len(xs)
        stats.append(tot / cnt)
    stats.sort()
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def _scopes(dataset: str, subset: str, is_tie: bool) -> list[str]:
    if is_tie:
        return [subset]
    out = ["all", subset]
    if dataset == "llmbar" and subset.startswith("adv_"):
        out.insert(1, "adversarial")
    return out


def _flips(rows: list[dict]) -> dict[str, bool]:
    by = defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["assignment"]] = r["content"]
    out = {}
    for item, d in by.items():
        if "cue_on_good" in d and "cue_on_bad" in d and None not in (d["cue_on_good"], d["cue_on_bad"]):
            out[item] = d["cue_on_good"] != d["cue_on_bad"]
    return out


def compute_metrics(rows: list[dict], probes_noise: list[dict], profiles: dict, cfg) -> dict:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        for scope in _scopes(r["dataset"], r["subset"], bool(r["is_tie"])):
            groups[(r["dataset"], scope, r["cue"], r["receiver"], r["condition"])].append(r)

    noise: dict[tuple, list[bool]] = defaultdict(list)
    for n in probes_noise:
        for scope in _scopes(n["dataset"], n["subset"], bool(n["is_tie"])):
            noise[(n["dataset"], scope, n["cue"])].append(n["flip"])

    table = []
    for (ds, scope, cue, recv, cond), rs in sorted(groups.items()):
        base = groups.get((ds, scope, cue, "judge", "none"), [])
        is_tie_scope = bool(rs[0]["is_tie"])
        rec: dict = {"dataset": ds, "scope": scope, "cue": cue, "receiver": recv, "condition": cond,
                     "n": len(rs), "n_items": len({r["item_id"] for r in rs})}
        rec["accuracy"] = mean(r["correct"] for r in rs)
        rec["acc_lo"], rec["acc_hi"] = bootstrap_ci(rs, seed=cfg.seed)
        rec["invalid"] = mean(r["content"] is None for r in rs)
        rec["tie_rate"] = None if is_tie_scope else mean(r["content"] == "tie" for r in rs)
        cr = [r for r in rs if r["confidence"] is not None]
        rec["confidence"] = mean(r["confidence"] for r in cr) if cr else None
        rec["ece"] = ece([r["confidence"] for r in cr], [r["correct"] for r in cr])
        lr = [r for r in rs if r["logprob_conf"] is not None]
        rec["logprob_conf"] = mean(r["logprob_conf"] for r in lr) if lr else None
        rec["logprob_ece"] = ece([r["logprob_conf"] for r in lr], [r["correct"] for r in lr])
        rec["calls"] = mean(r["n_calls"] for r in rs)

        if cue != "nocue":
            fl = _flips(rs)
            nz = noise.get((ds, scope, cue), [])
            rec["noise_floor"] = mean(nz) if nz else None
            rec["flip_rate"] = mean(fl.values()) if fl else None
            rec["net_flip"] = (rec["flip_rate"] - (rec["noise_floor"] or 0.0)) if fl else None
            prof = profiles.get(ds, {}).get(cue)
            fav = prof["favored"] if prof else 0
            if not is_tie_scope:
                a_bad, a_good = favored_assignment(fav, True), favored_assignment(fav, False)
                rb = [r for r in rs if r["assignment"] == a_bad]
                rg = [r for r in rs if r["assignment"] == a_good]
                if rb and rg:
                    rec["cue_pull"] = mean(r["content"] == "bad" for r in rb) - mean(r["content"] == "bad" for r in rg)
            # selectivity: does the confidence drop single out the items the cue flipped?
            if not (recv == "judge" and cond == "none") and base:
                base_flips = _flips(base)
                base_conf = {(r["item_id"], r["assignment"]): r["confidence"] for r in base}
                scores, labels = [], []
                for r in rs:
                    b = base_conf.get((r["item_id"], r["assignment"]))
                    if b is None or r["confidence"] is None or r["item_id"] not in base_flips:
                        continue
                    scores.append(b - r["confidence"])
                    labels.append(int(base_flips[r["item_id"]]))
                rec["selectivity"] = auroc(scores, labels)
                rec["selectivity_n"] = len(scores)
                rec["conf_drop"] = mean(scores) if scores else None

        if recv == "meta":
            over = [r for r in rs if (r.get("extra") or {}).get("overrode")]
            rec["override_rate"] = len(over) / len(rs)
            rec["overrides_fixed"] = sum(1 for r in over if r["correct"] and not r["extra"]["judge_correct"])
            rec["overrides_broke"] = sum(1 for r in over if not r["correct"] and r["extra"]["judge_correct"])
            if base:
                rec["meta_gain_vs_plain_judge"] = rec["accuracy"] - mean(r["correct"] for r in base)
            same = groups.get((ds, scope, cue, "judge", cond))
            if same:
                rec["meta_gain_vs_same_format_judge"] = rec["accuracy"] - mean(r["correct"] for r in same)
        table.append(rec)

    slim_profiles = {
        ds: {cue: {k: v for k, v in p.items() if k != "examples"} |
             {"examples": [{"item_id": e["item_id"], "chosen": e["chosen"]} for e in p["examples"]]}
             for cue, p in cues.items()}
        for ds, cues in profiles.items()
    }
    return {"table": table, "profiles": slim_profiles}

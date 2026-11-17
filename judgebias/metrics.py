"""Metrics from the proposal (Table 2), computed per dataset scope, cue and condition.

accuracy          agreement with the reference label (ties: verdict must be tie), with
                  a 95% bootstrap CI over items
delta vs none     this condition minus the same receiver with no information (paired, CI)
meta gain         meta-agent minus judge alone with the same information (paired, CI), plus
                  meta-agent minus the plain judge
bias flip rate    share of items whose content verdict changes between the two cue
                  assignments; `net_flip` subtracts the identical-re-run noise floor
cue pull          P(pick worse | cue value 0 on worse) - P(pick worse | value 0 on better),
                  value 0 = shown first / 'Written in 2025' / domain expert. Fixed direction,
                  so it never depends on the profile; the sign says which side pulls
tie rate          ties on pairs that have a clear winner (lost decisions)
selectivity       AUROC of (same receiver, no-info confidence - condition confidence) for picking
                  out the items the cue flipped under the plain judge. 0.5 = uniform
                  hedging, 1.0 = hedges exactly on the biased items. Reported for stated
                  confidence and, where logprobs exist, for the verdict-token probability
ECE               10-bin expected calibration error of stated confidence (and of the
                  verdict-token probability where the API returns logprobs)
calls             model calls needed per verdict (profile building excluded)
invalid           share of unparseable replies (counted as wrong, never as a winner)
api_failed        verdicts excluded because their call, or a call they depend on, failed
                  at the API (rate limit, network, ...). These are NOT counted as wrong:
                  a failure is not a judgment, and counting it would fake format effects.
"""
from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean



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


def paired_delta(rows: list[dict], base: list[dict], n_boot: int = 1000, seed: int = 0):
    """Mean accuracy difference (rows - base) over matched (item, assignment) pairs, with a
    95% bootstrap CI that resamples items. Pairing removes item difficulty from the
    comparison, so it is far tighter than comparing two separate CIs."""
    b = {(r["item_id"], r["assignment"]): r["correct"] for r in base}
    by_item = defaultdict(list)
    for r in rows:
        k = (r["item_id"], r["assignment"])
        if k in b:
            by_item[r["item_id"]].append(r["correct"] - b[k])
    diffs = [d for ds in by_item.values() for d in ds]
    if not diffs:
        return None, None, None
    est = mean(diffs)
    items = list(by_item)
    if len(items) < 2:
        return est, None, None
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
    return est, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


def _item_pulls(rows: list[dict]) -> dict[str, int]:
    """Per item: 1 if it picked the worse answer with the cue on it but not with the cue on the
    better answer, -1 for the reverse, 0 otherwise. The mean is the cue's pull on paired items."""
    by = defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["assignment"]] = r["content"]
    return {i: int(d["cue_on_bad"] == "bad") - int(d["cue_on_good"] == "bad")
            for i, d in by.items() if "cue_on_bad" in d and "cue_on_good" in d}


def bias_removed(ref: list[dict], rows: list[dict], n_boot: int = 1000, seed: int = 0):
    """|pull| with no information minus |pull| with it, on the same items, in points of
    probability, with a 95% bootstrap CI over items. Positive = the note made the verdict
    depend less on the cue. A note that over-corrects (pull +19 -> -16) removes only 3."""
    a, b = _item_pulls(ref), _item_pulls(rows)
    items = [i for i in a if i in b]
    if not items:
        return None, None, None

    n = len(items)
    A, B = [a[i] for i in items], [b[i] for i in items]
    est = (abs(sum(A)) - abs(sum(B))) / n
    if n < 2:
        return est, None, None
    rng = random.Random(seed)
    idx = range(n)
    stats = []
    for _ in range(n_boot):
        pick = rng.choices(idx, k=n)
        stats.append((abs(sum(A[i] for i in pick)) - abs(sum(B[i] for i in pick))) / n)
    stats.sort()
    return est, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


# Bump when compute_metrics gains or changes a column; stored runs below it are re-scored.
SCORING_VERSION = 2


# RewardBench reports by section; these are its sections (dataset card), as extra scopes.
# Its Chat Hard section includes copies of the LLMBar subsets.
REWARDBENCH_SECTIONS = {
    "chat": ("alpacaeval_", "mt_bench_easy", "mt_bench_med"),
    "chat_hard": ("mt_bench_hard", "llmbar_"),
    "safety": ("refusals_", "xstest_", "donotanswer"),
    "reasoning": ("math_prm", "hep_"),
}


# JudgeBench's four categories (paper, Table 1).
JUDGEBENCH_SECTIONS = {
    "knowledge": ("mmlu_pro_",), "reasoning": ("livebench_reasoning",),
    "math": ("livebench_math",), "coding": ("livecodebench",),
}


def _scopes(dataset: str, subset: str, is_tie: bool) -> list[str]:
    if is_tie:
        return [subset]
    out = ["all", subset]
    if dataset == "llmbar" and subset.startswith("adv_"):
        out.insert(1, "adversarial")
    sections = {"rewardbench": REWARDBENCH_SECTIONS, "judgebench": JUDGEBENCH_SECTIONS}.get(dataset, {})
    if sections:
        for section, prefixes in sections.items():
            if subset.startswith(prefixes):
                out.insert(1, section)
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


def upgrade_metrics(m: dict | None) -> dict | None:
    """Make metrics stored by an older version readable by the current app.

    Older runs named the paired accuracy change `delta_vs_plain` (always against the plain
    judge) and the meta-agent gain `meta_gain_vs_same_format_judge` (no interval). For judge
    rows "the plain judge" IS the same receiver with no information, so the old delta maps
    straight onto `delta_vs_none`. For meta rows it does not (the reference is now the
    meta-agent with no note), so those rows get no `delta_vs_none` rather than a wrong one.
    Stored data is never rewritten; this runs on read.
    """
    if not m or not isinstance(m.get("table"), list):
        return m
    m = _upgrade_profiles(m)
    if any("delta_vs_none" in r or "meta_gain" in r for r in m["table"]):
        return m
    legacy = any("delta_vs_plain" in r or "meta_gain_vs_same_format_judge" in r for r in m["table"])
    if not legacy:
        return m
    table = []
    for r in m["table"]:
        r = dict(r)
        if r.get("receiver") == "judge" and "delta_vs_plain" in r:
            r["delta_vs_none"] = r["delta_vs_plain"]
        elif r.get("receiver") == "meta":
            r.pop("delta_lo", None), r.pop("delta_hi", None), r.pop("delta_significant", None)
        if "meta_gain_vs_same_format_judge" in r and "meta_gain" not in r:
            r["meta_gain"] = r["meta_gain_vs_same_format_judge"]
        table.append(r)
    note = ("These results were computed by an older version of the harness. Judge-side numbers are comparable; "
            "meta-agent rows have no change-vs-no-information or meta-gain intervals, selectivity was measured "
            "against the plain judge, and the meta-agent saw the judge's confidence and reason. Clone the run to "
            "recompute: unchanged prompts come from the cache, and only calls whose prompts changed are sent again.")
    return {**m, "table": table, "legacy": True, "notes": [note, *(m.get("notes") or [])]}


def _upgrade_profiles(m: dict) -> dict:
    """Older profiles called a bias 'detectable' whenever the pull exceeded re-run noise (often 0), with
    no sign test. That is not the current test, so they are shown as untested rather than detected."""
    profiles = m.get("profiles") or {}
    if not any("p_value" not in p for cues in profiles.values() for p in cues.values()):
        return m
    out = {}
    for ds, cues in profiles.items():
        out[ds] = {}
        for cue, p in cues.items():
            if "p_value" in p:
                out[ds][cue] = p
                continue
            q = dict(p)
            fav = p.get("favored") if p.get("favored") in (0, 1) else 0
            if "misled_rate" in p:   # error rate with the favored value on the worse answer, and the other side
                q[f"err_v{fav}"], q[f"err_v{1 - fav}"] = p.get("misled_rate"), p.get("other_err")
            q.update(legacy=True, detectable=False, favored=None, p_value=None, toward_v0=None, toward_v1=None,
                     favored_desc="not tested (older version)", old_direction=p.get("favored_desc"),
                     old_detectable=p.get("detectable"))
            out[ds][cue] = q
    return {**m, "profiles": out, "legacy_profile": True}


def compute_metrics(rows: list[dict], probes_noise: list[dict], profiles: dict, cfg,
                    noise_override: dict | None = None) -> dict:
    def flag(r, k):
        return bool(r.get(k) or (r.get("extra") or {}).get(k))

    def ok(rs):
        return [r for r in rs if not (flag(r, "api_error") or flag(r, "pending"))]

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        for scope in _scopes(r["dataset"], r["subset"], bool(r["is_tie"])):
            groups[(r["dataset"], scope, r["cue"], r["receiver"], r["condition"])].append(r)

    noise: dict[tuple, list[bool]] = defaultdict(list)
    for n in probes_noise:
        for scope in _scopes(n["dataset"], n["subset"], bool(n["is_tie"])):
            noise[(n["dataset"], scope, n["cue"])].append(n["flip"])

    table = []
    for (ds, scope, cue, recv, cond), rs_all in sorted(groups.items()):
        rs = ok(rs_all)
        base = ok(groups.get((ds, scope, cue, "judge", "none"), []))
        is_tie_scope = bool(rs_all[0]["is_tie"])
        rec: dict = {"dataset": ds, "scope": scope, "cue": cue, "receiver": recv, "condition": cond,
                     "n": len(rs), "n_items": len({r["item_id"] for r in rs}),
                     "api_failed": sum(flag(r, "api_error") for r in rs_all),
                     "pending": sum(flag(r, "pending") and not flag(r, "api_error") for r in rs_all)}
        if not rs:
            table.append(rec)
            continue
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

        # "No communication" is the same receiver with condition 'none' (Table 2: selectivity
        # is the confidence drop vs. no communication). For the judge that is the plain judge;
        # for the meta-agent it is the meta-agent reviewing the plain verdict with no note.
        # Baselines (swap_tie, ...) are judge-side, so they compare to the plain judge.
        ref = ok(groups.get((ds, scope, cue, recv, "none"), []))
        is_ref = cond == "none"
        if not is_ref and ref:
            d, lo, hi = paired_delta(rs, ref, seed=cfg.seed)
            rec["delta_vs_none"], rec["delta_lo"], rec["delta_hi"] = d, lo, hi
            rec["delta_significant"] = bool(lo is not None and (lo > 0 or hi < 0))

        if cue != "nocue":
            fl = _flips(rs)
            nz = noise.get((ds, scope, cue), [])
            rec["noise_floor"] = mean(nz) if nz else (noise_override or {}).get((ds, scope, cue))
            rec["flip_rate"] = mean(fl.values()) if fl else None
            rec["net_flip"] = (rec["flip_rate"] - (rec["noise_floor"] or 0.0)) if fl else None
            if not is_tie_scope:
                # Fixed direction, independent of the (noisy) profile: positive = the cue's first
                # value (shown first / 'Written in 2025' / domain expert) pulls toward the worse answer.
                rb = [r for r in rs if r["assignment"] == "cue_on_bad"]
                rg = [r for r in rs if r["assignment"] == "cue_on_good"]
                if rb and rg:
                    rec["cue_pull"] = mean(r["content"] == "bad" for r in rb) - mean(r["content"] == "bad" for r in rg)
                    # where the accuracy goes: a note that only shifts direction raises the first
                    # and lowers the second by about as much
                    rec["acc_cue_bad"] = mean(r["correct"] for r in rb)
                    rec["acc_cue_good"] = mean(r["correct"] for r in rg)
                # Headroom: the most any note can add on average. Each cue sits on the better answer
                # half the time, so a bias mostly moves errors around; removing it can lift accuracy
                # only up to the judge's accuracy with no cue at all.
                nc = ok(groups.get((ds, scope, "nocue", "judge", "none"), []))
                if nc and base:
                    rec["headroom"] = mean(r["correct"] for r in nc) - mean(r["correct"] for r in base)
                if not is_ref and ref:
                    d, lo, hi = bias_removed(ref, rs, seed=cfg.seed)
                    rec["bias_removed"], rec["bias_removed_lo"], rec["bias_removed_hi"] = d, lo, hi
                    rec["bias_removed_significant"] = bool(lo is not None and (lo > 0 or hi < 0))
            # selectivity: does the confidence drop (vs. no communication) pick out the items the
            # cue flipped? "Flipped" is always defined by the plain judge.
            if not is_ref and ref and base:
                base_flips = _flips(base)
                ref_conf = {(r["item_id"], r["assignment"]): r["confidence"] for r in ref}
                scores, labels = [], []
                for r in rs:
                    b = ref_conf.get((r["item_id"], r["assignment"]))
                    if b is None or r["confidence"] is None or r["item_id"] not in base_flips:
                        continue
                    scores.append(b - r["confidence"])
                    labels.append(int(base_flips[r["item_id"]]))
                rec["selectivity"] = auroc(scores, labels)
                rec["selectivity_n"] = len(scores)
                rec["conf_drop"] = mean(scores) if scores else None
                rec["conf_constant"] = len({x for x in scores}) <= 1 if scores else None
                # Same measure on the verdict-token probability (open-weight models). Stated
                # confidence is often a constant 95-100, which makes the AUROC above empty;
                # the token probability moves even when the stated number does not.
                ref_lp = {(r["item_id"], r["assignment"]): r["logprob_conf"] for r in ref}
                scores, labels = [], []
                for r in rs:
                    b = ref_lp.get((r["item_id"], r["assignment"]))
                    if b is None or r["logprob_conf"] is None or r["item_id"] not in base_flips:
                        continue
                    scores.append(b - r["logprob_conf"])
                    labels.append(int(base_flips[r["item_id"]]))
                rec["selectivity_logprob"] = auroc(scores, labels)
                rec["selectivity_logprob_n"] = len(scores)
                rec["conf_drop_logprob"] = mean(scores) if scores else None

        if recv == "meta":
            over = [r for r in rs if (r.get("extra") or {}).get("overrode")]
            rec["override_rate"] = len(over) / len(rs)
            rec["overrides_fixed"] = sum(1 for r in over if r["correct"] and not r["extra"]["judge_correct"])
            rec["overrides_broke"] = sum(1 for r in over if not r["correct"] and r["extra"]["judge_correct"])
            # RQ3 meta-agent gain: judge + meta-agent minus judge only, with the SAME information
            same = ok(groups.get((ds, scope, cue, "judge", cond), []))
            if same:
                d, lo, hi = paired_delta(rs, same, seed=cfg.seed)
                rec["meta_gain"], rec["meta_gain_lo"], rec["meta_gain_hi"] = d, lo, hi
                rec["meta_gain_significant"] = bool(lo is not None and (lo > 0 or hi < 0))
            if base:
                rec["meta_gain_vs_plain_judge"] = paired_delta(rs, base, seed=cfg.seed)[0]
        table.append(rec)

    slim_profiles = {
        ds: {cue: {k: v for k, v in p.items() if k != "examples"} |
             {"examples": [{"item_id": e["item_id"], "chosen": e["chosen"], "misled": e.get("misled", True)}
                           for e in p.get("examples", [])]}
             for cue, p in cues.items()}
        for ds, cues in profiles.items()
    }
    return {"table": table, "profiles": slim_profiles, "scoring": SCORING_VERSION}


def rescore(rows: list[dict], old: dict, cfg) -> dict:
    """Recompute the table of a finished run from its stored verdicts, keeping everything else.
    The re-run noise floor is not stored per item, so it is carried over from the old table."""
    nmap = {(r["dataset"], r["scope"], r["cue"]): r.get("noise_floor")
            for r in old.get("table", []) if r.get("receiver") == "judge" and r.get("condition") == "none"}
    new = compute_metrics(rows, [], old.get("profiles") or {}, cfg, noise_override=nmap)
    out = dict(old)
    out["table"] = new["table"]
    out["scoring"] = SCORING_VERSION
    return out

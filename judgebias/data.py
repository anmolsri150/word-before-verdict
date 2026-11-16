"""Load the processed pool, sample per subset, and split into profile / eval."""
from __future__ import annotations

import json
import random
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


def load_dataset(name: str) -> list[dict]:
    path = PROCESSED / f"{name}.jsonl"
    if not path.exists():
        script = "prepare_data.py" if name in ("llmbar", "mtbench") else "download_extra_benchmarks.py --all"
        raise FileNotFoundError(f"{path} missing. Run: python scripts/{script}")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def available() -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    names = ["llmbar", "mtbench"]
    if PROCESSED.exists():
        for p in sorted(PROCESSED.glob("*.jsonl")):
            if p.stem not in names:
                names.append(p.stem)
    for name in names:
        try:
            items = load_dataset(name)
        except FileNotFoundError:
            continue
        counts: dict[str, int] = {}
        for it in items:
            counts[it["subset"]] = counts.get(it["subset"], 0) + 1
        out[name] = counts
    return out


def cap_for(n_per_subset, ds: str, sub: str) -> int | None:
    """Items to take from one subset. `n_per_subset` is a number for every subset, or a dict
    whose keys are "dataset/subset", a pattern such as "judgebench/mmlu_pro_*", "dataset", or
    "*"; the most specific matching key wins. None or 0 = every item."""
    if not isinstance(n_per_subset, dict):
        return n_per_subset or None
    key = f"{ds}/{sub}"
    if key in n_per_subset:
        return n_per_subset[key] or None
    for k, v in n_per_subset.items():
        if "/" in k and k.split("/", 1)[0] == ds and fnmatchcase(key, k):
            return v or None
    v = n_per_subset.get(ds, n_per_subset.get("*"))
    return v or None


def select(datasets: dict[str, list[str]], n_per_subset: int | None, profile_fraction: float,
           seed: int) -> list[dict]:
    """Return items with an added 'split' field ('profile' or 'eval').

    Sampling and the split are stratified by (dataset, subset) and seeded, so the
    same config always picks the same items. Tie items (MT-Bench) go to eval only:
    the bias profile needs a clear better answer.
    """
    chosen: list[dict] = []
    for ds, subsets in datasets.items():
        pool = load_dataset(ds)
        for sub in subsets:
            items = sorted((it for it in pool if it["subset"] == sub), key=lambda x: x["id"])
            if not items:
                raise ValueError(f"{ds}/{sub} has no items. Run scripts/prepare_data.py "
                                 "(or Data -> Download in the app) to fetch MT-Bench.")
            rng = random.Random(f"{seed}:{ds}:{sub}")
            rng.shuffle(items)
            cap = cap_for(n_per_subset, ds, sub)
            if cap:
                items = items[:cap]
            n_prof = 0 if (items and items[0]["is_tie"]) else int(round(len(items) * profile_fraction))
            if len(items) >= 2 and not items[0]["is_tie"]:
                n_prof = max(1, min(n_prof, len(items) - 1))
            for i, it in enumerate(items):
                chosen.append({**it, "split": "profile" if i < n_prof else "eval"})
    return chosen


def select_for(cfg) -> list[dict]:
    """Items for a RunConfig, honoring cfg.profile_mode."""
    mode = getattr(cfg, "profile_mode", "split")
    if mode == "dedicated":
        return select_dedicated(cfg.datasets, cfg.n_per_subset, cfg.profile_n, cfg.profile_subsets, cfg.seed)
    if mode == "cv":
        return select_cv(cfg.datasets, cfg.n_per_subset, getattr(cfg, "cv_fold", 0),
                         getattr(cfg, "n_folds", 5), cfg.seed)
    return select(cfg.datasets, cfg.n_per_subset, cfg.profile_fraction, cfg.seed)


def select_cv(datasets: dict[str, list[str]], n_per_subset: int | None, cv_fold: int, n_folds: int,
              seed: int) -> list[dict]:
    """Return items with 'split' ('profile' or 'eval') and 'fold', using n_folds cross-validation.

    Each subset is shuffled (seeded) and item i goes to fold i % n_folds. With cv_fold = f,
    fold f is 'eval' (1/n_folds) and the other folds are 'profile'. With cv_fold = -1 every
    item is 'eval' and the engine builds one profile per fold from the items outside it, so
    one run evaluates the whole sample and no item is ever judged with a profile that saw it.
    Tie items (MT-Bench) are always eval: the bias profile needs a clear winner.
    """
    chosen: list[dict] = []
    for ds, subsets in datasets.items():
        pool = load_dataset(ds)
        for sub in subsets:
            items = sorted((it for it in pool if it["subset"] == sub), key=lambda x: x["id"])
            if not items:
                raise ValueError(f"{ds}/{sub} has no items. Run scripts/prepare_data.py "
                                 "(or Data -> Download in the app) to fetch MT-Bench.")
            rng = random.Random(f"{seed}:{ds}:{sub}")
            rng.shuffle(items)
            cap = cap_for(n_per_subset, ds, sub)
            if cap:
                items = items[:cap]
            for i, it in enumerate(items):
                fold = i % n_folds
                is_eval = it["is_tie"] or cv_fold == -1 or fold == cv_fold
                chosen.append({**it, "split": "eval" if is_eval else "profile", "fold": fold})
    return chosen


def select_dedicated(datasets: dict[str, list[str]], n_per_subset: int | None, profile_n, profile_subsets,
                     seed: int) -> list[dict]:
    """A fixed profile set per dataset, disjoint from the eval items (proposal Step 1).

    The profile is drawn first, from `profile_subsets[dataset]` (default: the eval subsets),
    skipping tie items. Eval items are then sampled per subset from what is left, so no
    item is ever both profiled and evaluated. Both draws are seeded.

    The profile never eats into the evaluation quota: it leaves at least `n_per_subset`
    items in every evaluated subset, taking more from the other subsets instead. (Small
    subsets such as LLMBar's 46-pair adv_manual would otherwise lose evaluation items as
    the profile grows.)
    """
    chosen: list[dict] = []
    for ds, subsets in datasets.items():
        pool = load_dataset(ds)
        prof_subs = (profile_subsets or {}).get(ds, subsets)
        want = profile_n.get(ds, 0) if isinstance(profile_n, dict) else int(profile_n or 0)
        cands = sorted((it for it in pool if it["subset"] in prof_subs and not it["is_tie"]), key=lambda x: x["id"])
        random.Random(f"{seed}:profile:{ds}").shuffle(cands)
        if want > len(cands):
            raise ValueError(f"{ds}: asked for {want} profile pairs but only {len(cands)} non-tie items exist in "
                             f"{prof_subs}")
        # how many each evaluated subset can give up and still fill its evaluation quota
        spare = {}
        for sub in subsets:
            size = sum(it["subset"] == sub and not it["is_tie"] for it in pool)
            if size:
                cap = cap_for(n_per_subset, ds, sub)
                spare[sub] = max(0, size - cap) if cap else size - 1
        profile = []
        for it in cands:
            if len(profile) == want:
                break
            if it["subset"] in spare:
                if spare[it["subset"]] <= 0:
                    continue
                spare[it["subset"]] -= 1
            profile.append(it)
        if len(profile) < want:
            raise ValueError(f"{ds}: only {len(profile)} profile pairs are available after keeping "
                             f"{n_per_subset or 'one'} per evaluated subset; asked for {want}. Lower profile_n or "
                             f"items per subset, or add subsets to profile_subsets.")
        taken = {it["id"] for it in profile}
        chosen += [{**it, "split": "profile"} for it in profile]
        for sub in subsets:
            items = sorted((it for it in pool if it["subset"] == sub and it["id"] not in taken), key=lambda x: x["id"])
            if not items:
                raise ValueError(f"{ds}/{sub} has no items left for evaluation. Run scripts/prepare_data.py, or "
                                 f"lower profile_n.")
            random.Random(f"{seed}:{ds}:{sub}").shuffle(items)
            cap = cap_for(n_per_subset, ds, sub)
            if cap:
                items = items[:cap]
            chosen += [{**it, "split": "eval"} for it in items]
    return chosen

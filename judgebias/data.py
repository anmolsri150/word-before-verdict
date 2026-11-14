"""Load the processed pool, sample per subset, and split into profile / eval."""
from __future__ import annotations

import json
import random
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
            if n_per_subset:
                items = items[:n_per_subset]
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
    """Return items with an added 'split' field ('profile' or 'eval') using n_folds cross-validation.

    Items in fold `cv_fold` are assigned to 'eval' (1/n_folds, e.g. 20% for 5-fold);
    all other folds are assigned to 'profile' ((n_folds - 1)/n_folds, e.g. 80%).
    Tie items (MT-Bench) go to eval only, since the bias profile needs a clear winner.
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
            if n_per_subset:
                items = items[:n_per_subset]
            is_tie = bool(items and items[0]["is_tie"])
            if is_tie:
                for it in items:
                    chosen.append({**it, "split": "eval"})
            else:
                for i, it in enumerate(items):
                    split = "eval" if (i % n_folds) == cv_fold else "profile"
                    chosen.append({**it, "split": split})
    return chosen


def select_dedicated(datasets: dict[str, list[str]], n_per_subset: int | None, profile_n, profile_subsets,
                     seed: int) -> list[dict]:
    """A fixed profile set per dataset, disjoint from the eval items (proposal Step 1).

    The profile is drawn first, from `profile_subsets[dataset]` (default: the eval subsets),
    skipping tie items. Eval items are then sampled per subset from what is left, so no
    item is ever both profiled and evaluated. Both draws are seeded.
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
        profile = cands[:want]
        taken = {it["id"] for it in profile}
        chosen += [{**it, "split": "profile"} for it in profile]
        for sub in subsets:
            items = sorted((it for it in pool if it["subset"] == sub and it["id"] not in taken), key=lambda x: x["id"])
            if not items:
                raise ValueError(f"{ds}/{sub} has no items left for evaluation. Run scripts/prepare_data.py, or "
                                 f"lower profile_n.")
            random.Random(f"{seed}:{ds}:{sub}").shuffle(items)
            if n_per_subset:
                items = items[:n_per_subset]
            chosen += [{**it, "split": "eval"} for it in items]
    return chosen

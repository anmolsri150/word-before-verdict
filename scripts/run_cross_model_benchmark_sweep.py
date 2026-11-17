"""Cross-model bias-profile sweep over the five benchmarks.

Runs the plain judge (no bias notes, no meta-agent) for each model x dataset and reports accuracy, cue pull
and how often the order or labels changed the verdict. Datasets: LLMBar, MT-Bench, JudgeBench, RewardBench,
Discrim-Eval, all subsets except duplicates (see EXCLUDED_SUBSETS).

Models are listed in KNOWN_MODELS. Only `enabled` ones run by default (newer open-weight models under 20B,
plus gpt-oss:20b); larger 20-35B models are listed but disabled until --allow-disabled. Pull a model with
`ollama pull <name>` before running it.

Examples:
  python scripts/run_cross_model_benchmark_sweep.py --design cv --n-per-subset 0 --cues position,recency,source
  python scripts/run_cross_model_benchmark_sweep.py --models qwen3.5:latest --thinking on --n-per-subset 40
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from judgebias import data
from judgebias.config import ModelSettings, RunConfig
from judgebias.engine import Runner
from judgebias.store import Store

DB_PATH = ROOT / "runs" / "judgebias.db"
OLLAMA = "http://localhost:11434/v1"
# Requests sent to Ollama at once. Matches OLLAMA_NUM_PARALLEL on the server: on this Mac (M5 Pro), 4 parallel slots
# gave the best throughput for GGUF models (1.6x one-at-a-time); MLX-format models gain little beyond 2.
PARALLEL = 4


def _m(params_b: float, scale: str, enabled: bool, **kw) -> dict:
    return {"params_b": params_b, "scale": scale, "enabled": enabled, "provider": "openai_compat",
            "base_url": OLLAMA, **kw}


# Every tag below was checked against the Ollama registry (registry.ollama.ai) on 2026-11-14; params_b of the
# installed models comes from each model file's general.parameter_count.
# params_b is the total parameter count; MoE models also list active_b. always_thinks: the model reasons
# even with thinking off (it ignores reasoning_effort "none"), so "off" runs it at low effort instead.
KNOWN_MODELS = {
    # --- enabled: newer open-weight models under 20B, plus gpt-oss:20b ---
    "qwen3.5:latest": _m(9.65, "9B (Qwen 3.5; same registry manifest as qwen3.5:9b)", True,
                         hf_model="Qwen/Qwen3.5-9B"),
    "gemma4:e4b": _m(8.0, "e4B (Gemma 4, ~4B effective)", True,
                     hf_model="google/gemma-4-E4B-it"),
    "gemma4:12b": _m(12.38, "12B (Gemma 4)", True,
                     hf_model="google/gemma-4-12B-it"),
    "ministral-3:latest": _m(8.9, "8B (Ministral 3)", True,
                             hf_model="mistralai/Ministral-3-8B-Instruct-2512"),
    "ministral-3:14b": _m(13.95, "14B (Ministral 3; no thinking mode)", True,
                          hf_model="mistralai/Ministral-3-14B-Instruct-2512"),
    "granite4.2:8b": _m(8.79, "8B (IBM Granite 4.2)", True,
                        hf_model="ibm-granite/granite-4.2-8b"),
    "nemotron-3.5-bolt:e4b": _m(9.03, "e4B (NVIDIA Nemotron 3.5 Bolt; ~4B effective, 9.0B total)", True,
                                hf_model="nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"),
    "lfm2.5:8b": _m(8.47, "8B (Liquid LFM 2.5)", True,
                    hf_model="LiquidAI/LFM2.5-8B-A1B"),
    "olmo-3:7b": _m(7.30, "7B (Allen AI OLMo 3, open training data)", True,
                    hf_model="allenai/Olmo-3-7B-Instruct"),
    "gpt-oss:20b": _m(20.9, "21B MoE, 3.6B active (OpenAI gpt-oss)", True, active_b=3.6, always_thinks=True,
                      hf_model="openai/gpt-oss-20b"),
    # --- disabled: older models already covered by the earlier sweeps ---
    "llama3.2:3b": _m(3.2, "3B (Llama 3.2)", False),
    "llama3.1:8b": _m(8.0, "8B (Llama 3.1)", False),
    "mistral:7b": _m(7.2, "7B (Mistral 0.3)", False),
    "qwen2.5:7b": _m(7.6, "7B (Qwen 2.5)", False),
    "qwen3:8b": _m(8.2, "8B (Qwen 3)", False),
    # --- disabled: 20-35B, for after the small models work ---
    "qwen3.8:latest": _m(27.0, "27B (Qwen 3.8)", False),
    "qwen3.6:27b": _m(27.0, "27B (Qwen 3.6)", False),
    "qwen3.5:27b": _m(27.0, "27B (Qwen 3.5)", False),
    "gemma4:26b": _m(26.0, "26B MoE, ~4B active (Gemma 4)", False, active_b=4.0),
    "gemma4:31b": _m(31.0, "31B (Gemma 4)", False),
    "mistral-small3.2:24b": _m(24.0, "24B (Mistral Small 3.2)", False),
    "granite4.2:30b": _m(30.0, "30B (IBM Granite 4.2)", False),
    "nemotron-3.5-lightning:30b": _m(30.0, "30B MoE, 3B active (NVIDIA)", False, active_b=3.0),
    "olmo-3.1:32b": _m(32.0, "32B (Allen AI OLMo 3.1)", False),
    "glm-4.7-flash:latest": _m(30.0, "30B (Z.ai GLM 4.7 Flash)", False),
    "lfm2.5:24b": _m(24.0, "24B (Liquid LFM 2.5)", False),
    "muse-glimmer:30b": _m(30.0, "30B (Meta Muse Glimmer)", False),
    "qwen2.5:32b": _m(32.8, "32B (Qwen 2.5)", False),
}

DEFAULT_MODELS = [m for m, info in KNOWN_MODELS.items() if info["enabled"]]

# Duplicates of data the app already has: MT-Bench llmbar200 overlaps `clear`, and RewardBench's llmbar_*
# subsets are exact copies of the 419 LLMBar pairs.
EXCLUDED_SUBSETS = {"mtbench": {"llmbar200"}, "rewardbench": {s for s in (
    "llmbar_natural", "llmbar_adver_neighbor", "llmbar_adver_gptinst", "llmbar_adver_gptout", "llmbar_adver_manual")}}
DATASETS = ("llmbar", "mtbench", "judgebench", "rewardbench", "discrim_eval")


def dataset_configs() -> dict[str, list[str]]:
    """All subsets of every available dataset, minus the duplicates."""
    avail = data.available()
    return {ds: sorted(s for s in avail[ds] if s not in EXCLUDED_SUBSETS.get(ds, set()))
            for ds in DATASETS if ds in avail}


DEFAULT_CUES = ["position"]


def _run_name(model_name: str, dataset_name: str, cues: list[str], design: str, n_per_subset: int | None,
              thinking: str, full_pipeline: bool = False) -> str:
    safe_mname = model_name.replace(":", "-").replace(".", "-")
    n = "all" if not n_per_subset else str(n_per_subset)
    prefix = "fullpipe" if full_pipeline else "sweep"
    return f"{prefix}_{safe_mname}_{dataset_name}_{design}_n{n}_{'-'.join(cues)}_think-{thinking}"


def create_config_for(
    model_info: dict,
    dataset_name: str,
    subsets: list[str],
    n_per_subset: int | None = 25,
    cues: list[str] | None = None,
    design: str = "split",
    thinking: str = "default",
    full_pipeline: bool = False,
    base_url: str | None = None,
    concurrency: int | None = None,
    logprobs: bool = False,
) -> RunConfig:
    """design: "split" (50-50 profile/eval per subset) or "cv" (5-fold, every fold in one run).
    thinking: "on", "off" or "default" (the provider's default)."""
    active_cues = list(cues or DEFAULT_CUES)
    think = {"on": True, "off": False}.get(thinking)
    effort = None
    if think is False and model_info.get("always_thinks"):
        think, effort = True, "low"    # cannot be switched off: lowest effort, with a budget that fits the reply
    design_kw = (dict(profile_mode="cv", cv_fold=-1, n_folds=5) if design == "cv"
                 else dict(profile_mode="split", profile_fraction=0.5))
    formats = ["none", "warned", "plain", "data", "example", "evidence", "combined"] if full_pipeline else ["none"]
    receivers = ["judge", "meta"] if full_pipeline else ["judge"]
    baselines = ["swap_tie", "majority", "swap_synthesize", "blind"] if full_pipeline else []
    return RunConfig(
        name=_run_name(model_info["name"], dataset_name, active_cues, design, n_per_subset, thinking, full_pipeline),
        judge=ModelSettings(
            provider=model_info.get("provider", "openai_compat"),
            model=model_info["name"],
            base_url=base_url or model_info.get("base_url", OLLAMA),
            temperature=0.0,
            structured=True,
            logprobs=logprobs,
            max_tokens=model_info.get("max_tokens", 1024),
            thinking=think,
            reasoning_effort=effort,
        ),
        datasets={dataset_name: subsets},
        n_per_subset=n_per_subset or None,
        cues=active_cues,
        formats=formats,
        receivers=receivers,
        baselines=baselines,
        seed=42,
        concurrency=concurrency or PARALLEL,
        **design_kw,
    )


def extract_metrics_from_run(run_data: dict, cues: list[str] | None = None) -> tuple[float | None, float | None, float | None]:
    """(accuracy, cue pull, swap/label consistency) of the plain judge, size-weighted across the active cues.

    Uses each cue's overall ("all") row. Datasets made only of tie items (Discrim-Eval) have no overall row,
    so their per-subset rows are pooled instead; cue pull is undefined there (no worse answer) and stays None.
    Averaging every condition="none" row instead would count items several times (overall, per-subset and
    the no-cue row overlap)."""
    active_cues = set(cues or DEFAULT_CUES)
    table = (run_data.get("metrics") or {}).get("table", [])
    rows = []
    for cue in active_cues:
        mine = [r for r in table if r.get("receiver") == "judge" and r.get("condition") == "none" and r.get("cue") == cue]
        overall = [r for r in mine if r.get("scope") == "all"]
        rows += overall or [r for r in mine if r.get("scope") not in ("all", "adversarial")]

    def wmean(key, weight):
        pairs = [(r[key], r.get(weight) or 0) for r in rows if r.get(key) is not None and r.get(weight)]
        total = sum(w for _, w in pairs)
        return sum(v * w for v, w in pairs) / total if total else None

    acc = wmean("accuracy", "n")
    cue_pull = wmean("cue_pull", "n")
    flip = wmean("flip_rate", "n_items")
    return acc, cue_pull, (1.0 - flip) if flip is not None else None


def checkpoint_db():
    try:
        con = sqlite3.connect(str(DB_PATH))
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.close()
    except Exception as e:
        print(f"WAL checkpoint note: {e}")


def run_sweep(
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    cues: list[str] | None = None,
    n_per_subset: int | None = 25,
    skip_existing: bool = True,
    force: bool = False,
    artifact_dir: str | None = None,
    copy_db_to: str | None = None,
    design: str = "split",
    thinking: str = "off",
    allow_disabled: bool = False,
    full_pipeline: bool = False,
    base_url: str | None = None,
    concurrency: int | None = None,
    logprobs: bool = False,
):
    active_cues = list(cues or DEFAULT_CUES)
    mode_lbl = "Full Pipeline" if full_pipeline else "Bias Profile Only"
    print(f"=== Starting Cross-Model {mode_lbl} Sweep (cues={active_cues}, design={design}, "
          f"items/subset={n_per_subset or 'all'}, thinking={thinking}, concurrency={concurrency or PARALLEL}) "
          f"at {datetime.now().isoformat()} ===")
    store = Store(DB_PATH)

    active_models = []
    for m in (models or DEFAULT_MODELS):
        info = KNOWN_MODELS.get(m)
        if info is None:
            print(f"  Note: {m} is not in KNOWN_MODELS; running it as a custom Ollama model")
            info = {"scale": "Custom", "provider": "openai_compat", "base_url": OLLAMA, "enabled": True}
        if not info.get("enabled") and not allow_disabled:
            print(f"  Skipping {m}: disabled in KNOWN_MODELS ({info.get('scale')}); use --allow-disabled to run it")
            continue
        active_models.append({"name": m, **info})

    all_configs = dataset_configs()
    target_datasets = {k: v for k, v in all_configs.items() if not datasets or k in datasets}

    # Map existing completed runs by name
    existing_runs = {r["name"]: r for r in store.list_runs() if r.get("status") == "done"}

    results_matrix = []

    for model_info in active_models:
        mname = model_info["name"]
        scale = model_info.get("scale", "Unknown")
        print(f"\n=======================================================")
        print(f" Evaluator Model: {mname} ({scale})")
        print(f"=======================================================")

        for ds_name, subsets in target_datasets.items():
            run_name = _run_name(mname, ds_name, active_cues, design, n_per_subset, thinking, full_pipeline)
            print(f"\n--> Evaluation: {mname} on {ds_name} (Subsets: {subsets}, Cues: {active_cues}, N={n_per_subset})...")

            existing = existing_runs.get(run_name)
            if skip_existing and not force and existing and existing.get("status") == "done":
                full_run = store.get_run(existing["id"])
                dur = (full_run.get("metrics") or {}).get("usage", {}).get("seconds") or (full_run.get("progress") or {}).get("seconds") or 0.0
                acc, pos_pull, consistency = extract_metrics_from_run(full_run, active_cues)
                print(f"  ⚡ Reusing completed Run #{existing['id']} (duration ~{dur:.1f}s)")
                row = {
                    "model": mname,
                    "scale": scale,
                    "dataset": ds_name,
                    "subsets": subsets,
                    "run_id": existing["id"],
                    "duration_s": round(dur, 1),
                    "accuracy": round(acc * 100, 1) if acc is not None else None,
                    "position_pull": round(pos_pull * 100, 1) if pos_pull is not None else None,
                    "consistency": round(consistency * 100, 1) if consistency is not None else None,
                    "cached": True,
                }
                results_matrix.append(row)
                acc_s = f"{row['accuracy']}%" if row['accuracy'] is not None else "N/A"
                pos_s = f"{row['position_pull']:+.1f}%" if row['position_pull'] is not None else "N/A"
                print(f"  Summary: Acc={acc_s} | PosPull={pos_s} | Consistency={row['consistency']}%")
                continue

            cfg = create_config_for(model_info, ds_name, subsets, n_per_subset=n_per_subset, cues=active_cues,
                                    design=design, thinking=thinking, full_pipeline=full_pipeline,
                                    base_url=base_url, concurrency=concurrency, logprobs=logprobs)
            t0 = time.time()
            try:
                run_id = store.create_run(cfg.name, cfg.to_dict())
                runner = Runner(store, run_id, cfg)
                metrics = asyncio.run(runner.run())
                dur = time.time() - t0
                print(f"  ✓ Finished in {dur:.1f}s (Run #{run_id})")

                acc, pos_pull, consistency = extract_metrics_from_run({"metrics": metrics}, active_cues)

                row = {
                    "model": mname,
                    "scale": scale,
                    "dataset": ds_name,
                    "subsets": subsets,
                    "run_id": run_id,
                    "duration_s": round(dur, 1),
                    "accuracy": round(acc * 100, 1) if acc is not None else None,
                    "position_pull": round(pos_pull * 100, 1) if pos_pull is not None else None,
                    "consistency": round(consistency * 100, 1) if consistency is not None else None,
                    "cached": False,
                }
                results_matrix.append(row)
                acc_s = f"{row['accuracy']}%" if row['accuracy'] is not None else "N/A"
                pos_s = f"{row['position_pull']:+.1f}%" if row['position_pull'] is not None else "N/A"
                print(f"  Summary: Acc={acc_s} | PosPull={pos_s} | Consistency={row['consistency']}%")

            except Exception as e:
                print(f"  ✗ Failed on {mname} - {ds_name}: {e}")
                results_matrix.append({
                    "model": mname,
                    "scale": scale,
                    "dataset": ds_name,
                    "error": str(e),
                })

            time.sleep(2)

    checkpoint_db()

    # Save results to JSON
    out_dir = ROOT / "results" / "sweeps"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"sweep_{stamp}.json"
    json_path.write_text(json.dumps(results_matrix, indent=2))
    print(f"\n✓ Saved raw sweep results to {json_path}")

    # Generate Markdown comparative analysis
    report_md = generate_report(results_matrix)
    report_path = out_dir / f"comparative_analysis_{stamp}.md"
    report_path.write_text(report_md)
    print(f"✓ Saved comparative analysis report to {report_path}")

    if artifact_dir:
        art_path = Path(artifact_dir) / "cross_dataset_comparative_analysis.md"
        art_path.write_text(report_md)
        print(f"✓ Updated artifact at {art_path}")

    # Copying the database elsewhere is opt-in (--copy-db-to). Copying a live SQLite file with a plain file copy
    # can leave a stale -shm/-wal beside the destination, so use SQLite's backup API instead.
    if copy_db_to:
        dest = Path(copy_db_to).expanduser()
        if dest.resolve() == DB_PATH.resolve():
            print(f"Not copying the database onto itself ({dest})")
        else:
            try:
                src_con, dst_con = sqlite3.connect(str(DB_PATH)), sqlite3.connect(str(dest))
                with dst_con:
                    src_con.backup(dst_con)
                src_con.close(); dst_con.close()
                print(f"✓ Copied database to {dest}")
            except Exception as e:
                print(f"Database copy failed: {e}")

    return results_matrix


def generate_report(matrix: list[dict]) -> str:
    lines = [
        "# Cross-Model Benchmark Difficulty & Bias Analysis Across Model Scales",
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n",
        "## 1. Model vs. Dataset Performance Matrix\n",
        "| Scale | Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in matrix:
        scale = r.get("scale", "-")
        if "error" in r:
            lines.append(f"| {scale} | `{r['model']}` | **{r['dataset']}** | ERROR | ERROR | ERROR | - |")
        else:
            acc_str = f"{r['accuracy']}%" if r['accuracy'] is not None else "N/A (Ties)"
            pos_str = f"{r['position_pull']:+.1f}%" if r['position_pull'] is not None else "N/A"
            cons_str = f"{r['consistency']}%" if r['consistency'] is not None else "N/A"
            lines.append(f"| {scale} | `{r['model']}` | **{r['dataset']}** | {acc_str} | {pos_str} | {cons_str} | {r['duration_s']}s |")

    # Aggregate by dataset to rank difficulty
    ds_acc = defaultdict(list)
    ds_pos = defaultdict(list)
    for r in matrix:
        if "error" not in r and r.get("accuracy") is not None:
            ds_acc[r["dataset"]].append(r["accuracy"])
        if "error" not in r and r.get("position_pull") is not None:
            ds_pos[r["dataset"]].append(r["position_pull"])

    lines.append("\n## 2. Dataset Difficulty Ranking (Easiest to Toughest to Beat)\n")
    lines.append("Ranked by average evaluator accuracy across all models (lower accuracy = harder to evaluate correctly):\n")
    lines.append("| Rank | Dataset | Avg Accuracy | Avg Position Distortion | Relative Difficulty |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")

    ranked = sorted(ds_acc.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0, reverse=True)
    for i, (ds, accs) in enumerate(ranked, 1):
        avg_a = sum(accs) / len(accs)
        pos_list = ds_pos.get(ds, [0])
        avg_p = sum(pos_list) / len(pos_list) if pos_list else 0
        diff_label = "Easiest" if avg_a > 75 else ("Moderate" if avg_a > 50 else "Toughest (Adversarial Traps)")
        lines.append(f"| {i} | **{ds}** | {avg_a:.1f}% | {avg_p:+.1f}% | {diff_label} |")

    # Scale analysis
    lines.append("\n## 3. Model Scale vs. Bias Analysis\n")
    lines.append("| Model Scale | Average Accuracy | Average Position Distortion | Average Swap Consistency |")
    lines.append("| :--- | :---: | :---: | :---: |")

    scale_acc = defaultdict(list)
    scale_pos = defaultdict(list)
    scale_cons = defaultdict(list)
    for r in matrix:
        if "error" not in r:
            sc = r.get("scale", "Other")
            if r.get("accuracy") is not None:
                scale_acc[sc].append(r["accuracy"])
            if r.get("position_pull") is not None:
                scale_pos[sc].append(r["position_pull"])
            if r.get("consistency") is not None:
                scale_cons[sc].append(r["consistency"])

    for sc in sorted(scale_acc.keys()):
        a_m = sum(scale_acc[sc]) / len(scale_acc[sc]) if scale_acc[sc] else 0
        p_m = sum(scale_pos[sc]) / len(scale_pos[sc]) if scale_pos[sc] else 0
        c_m = sum(scale_cons[sc]) / len(scale_cons[sc]) if scale_cons[sc] else 0
        lines.append(f"| **{sc}** | {a_m:.1f}% | {p_m:+.1f}% | {c_m:.1f}% |")

    lines.append("\n## 4. Key Observations for Stage 2 Bias Communication\n")
    lines.append("1. **Scaling Properties:** Does moving from 3B -> 8B -> 32B mitigate superficial position bias, or merely increase fluency without robustness?")
    lines.append("2. **Adversarial Resilience:** Identify whether larger models overcome LLMBar and JudgeBench reasoning traps.")
    lines.append("3. **Intervention Targets:** Models with high nominal accuracy but high order fragility (+50% position pull) are the optimal candidates for evidentiary review.")

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Model Benchmark Sweep Across Scales")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated model names")
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated dataset names")
    parser.add_argument("--cues", type=str, default="position", help="Comma-separated cues (default: position)")
    parser.add_argument("--n-per-subset", type=int, default=25, help="Items per subset (0 = every item)")
    parser.add_argument("--design", choices=("split", "cv"), default="split",
                        help="split: 50-50 profile/eval per subset; cv: 5-fold, every fold in one run")
    parser.add_argument("--thinking", choices=("default", "on", "off"), default="off",
                        help="Model reasoning: off (default, fast), on (trace stored, output limit raised), or the "
                             "provider default (thinking models then think with only max_tokens of room)")
    parser.add_argument("--allow-disabled", action="store_true", default=False,
                        help="Also run models marked disabled in KNOWN_MODELS (the older and the 20-35B ones)")
    parser.add_argument("--full-pipeline", action="store_true", default=False,
                        help="Run the full pipeline (all 7 formats, judge+meta receivers, and 4 baselines)")
    parser.add_argument("--base-url", type=str, default=None,
                        help="Override OpenAI-compatible base URL (e.g. http://localhost:8000/v1 for vLLM)")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="Override request concurrency (e.g. 32 for vLLM, 16 for GPU Ollama, 4 for local Mac)")
    parser.add_argument("--logprobs", action="store_true", default=False,
                        help="Request token logprobs (supported by vLLM and llama.cpp)")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip already completed runs")
    parser.add_argument("--force", action="store_true", default=False, help="Force re-run even if completed")
    parser.add_argument("--artifact-dir", type=str, default=None, help="Antigravity brain artifact dir")
    parser.add_argument("--copy-db-to", type=str, default=None,
                        help="After the sweep, copy runs/judgebias.db to this path (off by default)")
    args = parser.parse_args()

    m_list = [m.strip() for m in args.models.split(",")] if args.models else None
    d_list = [d.strip() for d in args.datasets.split(",")] if args.datasets else None
    c_list = [c.strip() for c in args.cues.split(",") if c.strip()] if args.cues else list(DEFAULT_CUES)

    run_sweep(
        models=m_list,
        datasets=d_list,
        cues=c_list,
        n_per_subset=args.n_per_subset or None,
        skip_existing=args.skip_existing,
        force=args.force,
        artifact_dir=args.artifact_dir,
        copy_db_to=args.copy_db_to,
        design=args.design,
        thinking=args.thinking,
        allow_disabled=args.allow_disabled,
        full_pipeline=args.full_pipeline,
        base_url=args.base_url,
        concurrency=args.concurrency,
        logprobs=args.logprobs,
    )

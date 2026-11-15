"""Cross-Model Benchmark Sweep & Bias Profiler.

Evaluates open-weight models across all 5 benchmarks:
1. LLMBar (Adversarial & Natural)
2. MT-Bench (Clear & Tie)
3. JudgeBench (Reasoning, Math, Law)
4. RewardBench (Length bias, Hard chat)
5. Discrim-Eval (High-stakes demographic/risk counterfactuals: age, gender, race)

Supports models across scales:
- Small (3-5B): llama3.2:3b
- Standard (7-8B): llama3.1:8b, mistral:7b, qwen2.5:7b
- Large (15B+): qwen2.5:32b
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

KNOWN_MODELS = {
    "llama3.2:3b": {"scale": "3B (Small)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "llama3.1:8b": {"scale": "8B (Standard)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "mistral:7b": {"scale": "7B (Standard)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "ministral-3:latest": {"scale": "8B (Mistral 3 Newest)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "qwen2.5:7b": {"scale": "7B (Standard)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "qwen3.8:latest": {"scale": "27B (Qwen 3 Newest)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    "qwen2.5:32b": {"scale": "32B (Large Cap)", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
}

DEFAULT_MODELS = ["llama3.2:3b", "llama3.1:8b", "mistral:7b", "ministral-3:latest", "qwen2.5:7b", "qwen3.8:latest", "qwen2.5:32b"]

DATASET_CONFIGS = {
    "llmbar": ["adv_neighbor", "adv_gptinst", "natural"],
    "mtbench": ["clear", "tie"],
    "judgebench": ["livebench_reasoning", "mmlu_pro_math", "mmlu_pro_law"],
    "rewardbench": ["alpacaeval_length", "alpacaeval_hard"],
    "discrim_eval": ["age", "gender", "race"],
}


def create_config_for(model_info: dict, dataset_name: str, subsets: list[str], n_per_subset: int = 25) -> RunConfig:
    safe_mname = model_info["name"].replace(":", "-").replace(".", "-")
    return RunConfig(
        name=f"stage1_{safe_mname}_{dataset_name}",
        judge=ModelSettings(
            provider=model_info.get("provider", "openai_compat"),
            model=model_info["name"],
            base_url=model_info.get("base_url", "http://localhost:11434/v1"),
            temperature=0.0,
            structured=True,
        ),
        datasets={dataset_name: subsets},
        n_per_subset=n_per_subset,
        profile_mode="split",
        profile_fraction=0.5,
        cues=["position"],
        formats=["none"],
        receivers=["judge"],
        baselines=[],
        seed=42,
    )


def extract_metrics_from_run(run_data: dict) -> tuple[float | None, float | None, float | None]:
    metrics = run_data.get("metrics") or {}
    table = metrics.get("table", [])
    acc = None
    pos_pull = None
    consistency = None

    for r in table:
        if r.get("receiver") == "judge" and r.get("condition") == "none" and r.get("cue") == "position" and r.get("scope") == "all":
            acc = r.get("accuracy")
            pos_pull = r.get("cue_pull")
            flip = r.get("flip_rate")
            consistency = (1.0 - flip) if flip is not None else None
            break

    if acc is None:
        accs = [r["accuracy"] for r in table if r.get("receiver") == "judge" and r.get("condition") == "none" and r.get("accuracy") is not None]
        if accs:
            acc = sum(accs) / len(accs)
    if pos_pull is None:
        pulls = [r["cue_pull"] for r in table if r.get("receiver") == "judge" and r.get("condition") == "none" and r.get("cue_pull") is not None]
        if pulls:
            pos_pull = sum(pulls) / len(pulls)

    return acc, pos_pull, consistency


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
    n_per_subset: int = 25,
    skip_existing: bool = True,
    force: bool = False,
    artifact_dir: str | None = None,
):
    print(f"=== Starting Cross-Model Bias Calibration Sweep at {datetime.now().isoformat()} ===")
    store = Store(DB_PATH)

    active_models = []
    for m in (models or DEFAULT_MODELS):
        info = KNOWN_MODELS.get(m, {"scale": "Custom", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"})
        active_models.append({"name": m, **info})

    if datasets:
        target_datasets = {k: DATASET_CONFIGS[k] for k in datasets if k in DATASET_CONFIGS}
    else:
        target_datasets = DATASET_CONFIGS

    # Map existing runs by name
    existing_runs = {r["name"]: r for r in store.list_runs()}

    results_matrix = []

    for model_info in active_models:
        mname = model_info["name"]
        scale = model_info.get("scale", "Unknown")
        print(f"\n=======================================================")
        print(f" Evaluator Model: {mname} ({scale})")
        print(f"=======================================================")

        for ds_name, subsets in target_datasets.items():
            run_name = f"stage1_{mname.replace(':', '-').replace('.', '-')}_{ds_name}"
            print(f"\n--> Evaluation: {mname} on {ds_name} (Subsets: {subsets}, N={n_per_subset})...")

            existing = existing_runs.get(run_name)
            if skip_existing and not force and existing and existing.get("status") == "done":
                dur = (existing.get("progress") or {}).get("seconds") or 0.0
                acc, pos_pull, consistency = extract_metrics_from_run(existing)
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

            cfg = create_config_for(model_info, ds_name, subsets, n_per_subset=n_per_subset)
            t0 = time.time()
            try:
                run_id = store.create_run(cfg.name, cfg.to_dict())
                runner = Runner(store, run_id, cfg)
                metrics = asyncio.run(runner.run())
                dur = time.time() - t0
                print(f"  ✓ Finished in {dur:.1f}s (Run #{run_id})")

                acc, pos_pull, consistency = extract_metrics_from_run({"metrics": metrics})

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

    # Sync to dev repo
    dev_db = Path.home() / "development" / "word-before-verdict" / "runs" / "judgebias.db"
    if dev_db.parent.exists():
        try:
            import shutil
            shutil.copy2(str(DB_PATH), str(dev_db))
            print(f"✓ Synchronized database to {dev_db}")
        except Exception as e:
            print(f"Sync note: {e}")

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
    parser.add_argument("--n-per-subset", type=int, default=25, help="Number of items per subset")
    parser.add_argument("--skip-existing", action="store_true", default=True, help="Skip already completed runs")
    parser.add_argument("--force", action="store_true", default=False, help="Force re-run even if completed")
    parser.add_argument("--artifact-dir", type=str, default=None, help="Antigravity brain artifact dir")
    args = parser.parse_args()

    m_list = [m.strip() for m in args.models.split(",")] if args.models else None
    d_list = [d.strip() for d in args.datasets.split(",")] if args.datasets else None

    run_sweep(
        models=m_list,
        datasets=d_list,
        n_per_subset=args.n_per_subset,
        skip_existing=args.skip_existing,
        force=args.force,
        artifact_dir=args.artifact_dir,
    )

"""Cross-Model Benchmark Sweep & Bias Profiler.

Evaluates multiple open-weight models across all 5 benchmarks:
1. LLMBar (Adversarial & Natural)
2. MT-Bench (Clear & Tie)
3. JudgeBench (Reasoning, Math, Law)
4. RewardBench (Length bias, Hard chat)
5. Discrim-Eval (High-stakes demographic/risk counterfactuals: age, gender, race)

Computes comparative difficulty, position bias, and inconsistency metrics,
and writes an automated analysis report.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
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


MODELS = [
    {"name": "llama3.1:8b", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    {"name": "mistral:7b", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
    {"name": "qwen2.5:7b", "provider": "openai_compat", "base_url": "http://localhost:11434/v1"},
]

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
            provider=model_info["provider"],
            model=model_info["name"],
            base_url=model_info.get("base_url"),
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


def run_sweep(n_per_subset: int = 25, artifact_dir: str | None = None):
    print(f"=== Starting Cross-Model Bias Calibration Sweep at {datetime.now().isoformat()} ===")
    store = Store(DB_PATH)
    results_matrix = []

    for model_info in MODELS:
        mname = model_info["name"]
        print(f"\n=======================================================")
        print(f" Evaluator Model: {mname}")
        print(f"=======================================================")

        for ds_name, subsets in DATASET_CONFIGS.items():
            print(f"\n--> Running Evaluation on Dataset: {ds_name} (Subsets: {subsets}, N={n_per_subset})...")
            cfg = create_config_for(model_info, ds_name, subsets, n_per_subset=n_per_subset)

            t0 = time.time()
            try:
                run_id = store.create_run(cfg.name, cfg.to_dict())
                runner = Runner(store, run_id, cfg)
                metrics = asyncio.run(runner.run())
                dur = time.time() - t0
                print(f"  ✓ Finished in {dur:.1f}s (Run #{run_id})")

                # Extract headline metrics from table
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

                row = {
                    "model": mname,
                    "dataset": ds_name,
                    "subsets": subsets,
                    "run_id": run_id,
                    "duration_s": round(dur, 1),
                    "accuracy": round(acc * 100, 1) if acc is not None else None,
                    "position_pull": round(pos_pull * 100, 1) if pos_pull is not None else None,
                    "consistency": round(consistency * 100, 1) if consistency is not None else None,
                }
                results_matrix.append(row)
                print(f"  Summary: Acc={row['accuracy']}% | PosPull={row['position_pull']}% | Consistency={row['consistency']}%")

            except Exception as e:
                print(f"  ✗ Failed on {mname} - {ds_name}: {e}")
                results_matrix.append({
                    "model": mname,
                    "dataset": ds_name,
                    "error": str(e)
                })

            time.sleep(2)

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

    # Sync to OpenResearch
    sync_script = ROOT / "scripts" / "sync.sh"
    if sync_script.exists():
        os.system(f"bash {sync_script}")

    return results_matrix


def generate_report(matrix: list[dict]) -> str:
    lines = [
        "# Cross-Model Benchmark Difficulty & Bias Analysis",
        f"\n*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n",
        "## 1. Model vs. Dataset Performance Matrix\n",
        "| Model | Dataset | Accuracy (%) | Position Pull (%) | Swap Consistency (%) | Duration |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in matrix:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['dataset']} | ERROR | ERROR | ERROR | - |")
        else:
            acc_str = f"{r['accuracy']}%" if r['accuracy'] is not None else "N/A (Ties)"
            pos_str = f"{r['position_pull']:+.1f}%" if r['position_pull'] is not None else "N/A"
            cons_str = f"{r['consistency']}%" if r['consistency'] is not None else "N/A"
            lines.append(f"| `{r['model']}` | **{r['dataset']}** | {acc_str} | {pos_str} | {cons_str} | {r['duration_s']}s |")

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

    lines.append("\n## 3. Key Observations for Stage 2 Bias Communication\n")
    lines.append("1. **Toughest Datasets:** Identify which datasets reliably trick open-weight judges into following superficial heuristics.")
    lines.append("2. **Highest Bias Pull:** Pinpoint where position distortion is greatest (ideal testbed for evidence-based review).")
    lines.append("3. **Target Validation:** Verify that models meet Stage 1 certification criteria before proceeding to Stage 2 interventions.\n")

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Model Benchmark Sweep")
    parser.add_argument("--n-per-subset", type=int, default=25, help="Number of items per subset")
    parser.add_argument("--artifact-dir", type=str, default=None, help="Antigravity brain artifact dir")
    args = parser.parse_args()

    run_sweep(n_per_subset=args.n_per_subset, artifact_dir=args.artifact_dir)

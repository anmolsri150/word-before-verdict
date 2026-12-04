#!/usr/bin/env bash
# Multi-benchmark sweep over the models enabled in KNOWN_MODELS (newer open-weight models under 20B,
# plus gpt-oss:20b). SWEEP_DESIGN=cv for 5-fold cross-validation, SWEEP_THINKING=on|off for reasoning.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEV_DIR="$HOME/development/word-before-verdict"
LOG_FILE="$WORKTREE_DIR/runs/multi_scale_sweep.log"
mkdir -p "$WORKTREE_DIR/runs" "$DEV_DIR/runs"

echo "=== Starting Multi-Scale Benchmark Evaluation Sweep at $(date) ===" | tee -a "$LOG_FILE"

"$WORKTREE_DIR/.venv/bin/python" "$WORKTREE_DIR/scripts/run_cross_model_benchmark_sweep.py" \
    --datasets "rewardbench,llmbar,mtbench,judgebench,discrim_eval" \
    --cues "position,recency,source" \
    --design "${SWEEP_DESIGN:-split}" \
    --thinking "${SWEEP_THINKING:-off}" \
    --n-per-subset 20 \
    --skip-existing \
    --artifact-dir "$HOME/.gemini/antigravity-cli/brain/795669c8-5e4c-4f5c-b33e-be7e96a95e4e" \
    2>&1 | tee -a "$LOG_FILE"

echo "=== Completed Multi-Scale Sweep at $(date) ===" | tee -a "$LOG_FILE"

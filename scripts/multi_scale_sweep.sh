#!/usr/bin/env bash
# Multi-Scale Multi-Benchmark Sweep across Small (3B), Standard (7-8B), and Large (32B) models
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKTREE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DEV_DIR="$HOME/development/word-before-verdict"
LOG_FILE="$WORKTREE_DIR/runs/multi_scale_sweep.log"
mkdir -p "$WORKTREE_DIR/runs" "$DEV_DIR/runs"

echo "=== Starting Multi-Scale Benchmark Evaluation Sweep at $(date) ===" | tee -a "$LOG_FILE"

"$WORKTREE_DIR/.venv/bin/python" "$WORKTREE_DIR/scripts/run_cross_model_benchmark_sweep.py" \
    --models "llama3.1:8b,mistral:7b,qwen2.5:7b,llama3.2:3b,qwen2.5:32b,ministral-3:latest,qwen3.8:latest" \
    --datasets "rewardbench,llmbar,mtbench,judgebench,discrim_eval" \
    --n-per-subset 20 \
    --skip-existing \
    --artifact-dir "$HOME/.gemini/antigravity-cli/brain/795669c8-5e4c-4f5c-b33e-be7e96a95e4e" \
    2>&1 | tee -a "$LOG_FILE"

echo "=== Completed Multi-Scale Sweep at $(date) ===" | tee -a "$LOG_FILE"

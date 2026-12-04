#!/usr/bin/env bash
# Overnight Automated Benchmark & Bias Profiling Runner
set -euo pipefail

DEV_DIR="$HOME/development/word-before-verdict"
cd "$DEV_DIR"

LOG_FILE="$DEV_DIR/runs/overnight_sweep.log"
mkdir -p "$DEV_DIR/runs"

echo "=== Starting Overnight Benchmark Evaluation Sweep at $(date) ===" | tee -a "$LOG_FILE"

# Wait for active run to finish if running
echo "Checking if background jobs are currently running..." | tee -a "$LOG_FILE"
while pgrep -f "judgebias.cli run" > /dev/null; do
    echo "  [$(date +%T)] Waiting for current judgebias run to finish..." | tee -a "$LOG_FILE"
    sleep 30
done

echo "Starting Cross-Model Multi-Dataset Bias Sweep (N=30 per subset)..." | tee -a "$LOG_FILE"
.venv/bin/python scripts/run_cross_model_benchmark_sweep.py \
    --n-per-subset 30 \
    --artifact-dir "$HOME/.gemini/antigravity-cli/brain/795669c8-5e4c-4f5c-b33e-be7e96a95e4e" \
    2>&1 | tee -a "$LOG_FILE"

echo "=== Completed Cross-Model Sweep at $(date) ===" | tee -a "$LOG_FILE"
# scripts/sync.sh is no longer called automatically (it force-pushes branches and copies the DB file).

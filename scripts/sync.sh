#!/usr/bin/env bash
# Syncs changes between ~/development/word-before-verdict and OpenResearch
set -euo pipefail

DEV_DIR="$HOME/development/word-before-verdict"
ORX_REPO="$HOME/OpenResearch/cs546-word-before-verdict"

echo "==> Syncing git branches from dev to OpenResearch..."
git -C "$DEV_DIR" push openresearch --all --force || true
git -C "$DEV_DIR" push openresearch --tags || true

echo "==> Syncing SQLite database..."
if [ -f "$DEV_DIR/runs/judgebias.db" ]; then
    cp "$DEV_DIR/runs/judgebias.db" "$ORX_REPO/runs/judgebias.db"
    echo "  Updated $ORX_REPO/runs/judgebias.db"
fi

echo "==> Done. Both repositories are in sync."

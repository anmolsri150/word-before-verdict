#!/usr/bin/env bash
# Syncs changes between ~/development/word-before-verdict and OpenResearch
set -euo pipefail

# DISABLED by default: this force-pushes every branch into the OpenResearch repo (overwriting any commits its
# agents made there) and copies the SQLite file while it may be in use, which can leave a mismatched -shm/-wal
# next to it ("database disk image is malformed"). Run it only on purpose, when no experiments are running:
#     JUDGEBIAS_ALLOW_SYNC=1 bash scripts/sync.sh
if [ "${JUDGEBIAS_ALLOW_SYNC:-}" != "1" ]; then
    echo "scripts/sync.sh is disabled. Set JUDGEBIAS_ALLOW_SYNC=1 to run it deliberately." >&2
    exit 1
fi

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

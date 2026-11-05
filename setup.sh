#!/usr/bin/env bash
# One-time setup on macOS or Linux:  ./setup.sh
# Creates .venv, installs deps, downloads MT-Bench human judgments, clones the
# original LLMBar repo into external/, and runs the test suite.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d .git ] && command -v git >/dev/null 2>&1; then
  echo "==> Initializing git repo"
  git init -q -b main
  git add -A
  git commit -q -m "Cue-injection testbed for bias communication to LLM judges" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_015XJ3WhUm6nS1cjEPJqkgc6" \
    && echo "   first commit created on branch main" || echo "   commit skipped (set git user.name/user.email, then commit)"
fi

echo "==> Python environment"
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  PY=""
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PY="$c"; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Need Python 3.10+. Easiest fix: brew install uv   (then re-run ./setup.sh)"; exit 1
  fi
  "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements.txt
fi

echo "==> Datasets (LLMBar is bundled; MT-Bench human judgments are downloaded)"
.venv/bin/python scripts/prepare_data.py || echo "   MT-Bench download failed; the llmbar200 fallback subset is still available."

echo "==> Original LLMBar repo (reference code and paper results) -> external/LLMBar"
if [ ! -d external/LLMBar ]; then
  git clone --depth 1 https://github.com/princeton-nlp/LLMBar.git external/LLMBar || echo "   clone skipped"
fi

[ -f .env ] || cp .env.example .env

echo "==> Tests"
.venv/bin/python -m pytest -q

cat <<'MSG'

Setup complete.
  Start the web app:   ./run.sh            (opens http://127.0.0.1:8000)
  Add API keys:        in the app under "API keys", or edit .env
  First run:           New run -> keep provider "mock" -> Start  (free, shows the whole pipeline)
MSG

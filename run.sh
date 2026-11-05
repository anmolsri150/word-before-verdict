#!/usr/bin/env bash
# Start the web app:  ./run.sh [--port 8000]
cd "$(dirname "$0")"
PORT=8000
if [ "${1:-}" = "--port" ] && [ -n "${2:-}" ]; then PORT="$2"; fi
if [ ! -x .venv/bin/python ]; then echo "Run ./setup.sh first."; exit 1; fi
( sleep 1.5; command -v open >/dev/null && open "http://127.0.0.1:${PORT}" ) &
echo "Judge Bias Lab at http://127.0.0.1:${PORT}  (Ctrl+C to stop)"
exec .venv/bin/python -m judgebias.cli serve --port "$PORT"

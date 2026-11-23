#!/usr/bin/env bash
# Runs the API (:8000), the background worker and the UI dev server (:5173) together.
# Ctrl-C stops all three.
set -euo pipefail
cd "$(dirname "$0")/.."

# Phoenix from `make up` (override or set empty to turn tracing off)
export PHOENIX_COLLECTOR_ENDPOINT="${PHOENIX_COLLECTOR_ENDPOINT-http://localhost:6006}"

pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

uv run uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app &
pids+=($!)
uv run python -m app.worker &
pids+=($!)

if [ ! -d ui/node_modules ]; then (cd ui && npm ci); fi
(cd ui && npm run dev -- --host 127.0.0.1 --port 5173) &
pids+=($!)

echo
echo "  API     http://localhost:8000/health"
echo "  UI      http://localhost:5173"
echo "  Traces  http://localhost:6006 (Phoenix)"
echo
wait -n

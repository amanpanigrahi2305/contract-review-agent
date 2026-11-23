#!/usr/bin/env bash
# Load test: API (2 uvicorn workers) + 2 job workers + Postgres, fake model, 10 users.
# Needs `make up` (Postgres on :5433). Uses its own database (cra_load).
set -euo pipefail
cd "$(dirname "$0")/.."

USERS=${LOADTEST_USERS:-10}
DURATION=${LOADTEST_DURATION:-60s}
PORT=${LOADTEST_PORT:-8001}
export DATABASE_URL=${LOADTEST_DATABASE_URL:-postgresql+psycopg://cra:cra@localhost:5433/cra_load}
export MODEL_MODE=fake JOB_MODE=worker PHOENIX_COLLECTOR_ENDPOINT= LLM_CACHE=false
export RUNLOG_PATH=var/loadtest-runlog.jsonl

mkdir -p loadtest/out
rm -f loadtest/out/run_*.csv
uv run python -m loadtest.prepare_db
uv run alembic upgrade head

pids=()
cleanup() { for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap cleanup EXIT

uv run uvicorn app.api.main:app --host 127.0.0.1 --port "$PORT" --workers 2 --log-level warning &
pids+=($!)
for _ in 1 2; do uv run python -m app.worker > /dev/null 2>&1 & pids+=($!); done

for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
  sleep 1
done

printf '{"users": %s, "spawn_rate": %s, "duration": "%s", "api_processes": 2, "job_workers": 2, "model": "fake"}\n' \
  "$USERS" "$USERS" "$DURATION" > loadtest/out/meta.json

PYTHONPATH=. uv run locust -f loadtest/locustfile.py --headless -u "$USERS" -r "$USERS" -t "$DURATION" \
  --host "http://127.0.0.1:$PORT" --csv loadtest/out/run --only-summary --stop-timeout 120
uv run python -m loadtest.report

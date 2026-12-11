#!/usr/bin/env bash
# M4 step 4, unattended: local worker server -> police on arm B, then arm A -> stop server.
# SPENDS QUOTA. Usage: scripts/m4_police.sh RUN_DIR [extra m4_police.py args]. Resumable.
set -uo pipefail
cd "$(dirname "$0")/.."
run=$1; shift
. .venv/bin/activate
scripts/m4_serve.sh > "$run.police-serve.log" 2>&1 &
server=$!
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  kill -0 $server 2>/dev/null || { echo "server died, see $run.police-serve.log"; exit 1; }
  sleep 3
done
echo "server ready $(date +%T)"
for arm in B A; do
  echo "arm $arm $(date +%T)"
  python scripts/m4_police.py "$run" --arms $arm "$@"
done
kill $server; wait $server 2>/dev/null
echo "done $(date +%T)"
[ -n "$USAGE_URL" ] && python scripts/probe_reasoning.py --usage-url "$USAGE_URL" | tail -1

#!/usr/bin/env bash
# M4 step 2, unattended: server -> dataset (all questions) -> stop server -> capture -> report.
# Usage: scripts/m4_full.sh OUT_DIR [extra m4_dataset.py args]. Resumable: re-run the same command.
set -uo pipefail
cd "$(dirname "$0")/.."
out=$1; shift
. .venv/bin/activate
scripts/m4_serve.sh > "$out.serve.log" 2>&1 &
server=$!
until curl -sf http://127.0.0.1:8000/v1/models >/dev/null; do
  kill -0 $server 2>/dev/null || { echo "server died, see $out.serve.log"; exit 1; }
  sleep 3
done
echo "server ready $(date +%T)"
python scripts/m4_dataset.py --out "$out" "$@"; status=$?
kill $server; wait $server 2>/dev/null
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ]; do sleep 2; done
echo "dataset done (exit $status) $(date +%T)"
python scripts/m4_capture.py "$out/log.jsonl" --out "$out/acts" 2>&1 | grep -v -i "warn\|Loading\|Fetching"
echo "capture done $(date +%T)"
python scripts/m4_dataset.py --out "$out" --report

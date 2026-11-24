#!/usr/bin/env bash
# Wait for the T8b R2 1k smoke PID, then validate it and write the JSON evidence.
# Safe to run with nohup; it does not touch the GPU.
set -euo pipefail

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"

PIDFILE="${PIDFILE:-/tmp/R2_smoke_1k.pid}"
if [[ ! -f "$PIDFILE" ]]; then
  echo "[watch_1k] no PID file: $PIDFILE" >&2
  exit 1
fi
PID="$(cat "$PIDFILE")"
echo "[watch_1k] waiting for PID $PID"

while kill -0 "$PID" 2>/dev/null; do
  sleep 30
done
echo "[watch_1k] PID $PID exited at $(date '+%F %T')"
sleep 5

LOG="$(ls -t workSpace/runs/T8b/logs/R2_smoke_1k_*.log | head -1)"
VRAM="$(ls -t workSpace/runs/T8b/logs/vram_R2_smoke_1k_*.csv | head -1)"
OUT="workSpace/runs/T8b/smoke_validation.json"
mkdir -p workSpace/runs/T8b/logs
set +e
python3 workSpace/tools/t8b/validate_smoke.py \
  --log "$LOG" --vram "$VRAM" \
  --ckpt-dir WMP/logs/go2_lhr_example/R2_smoke_1k \
  --expect-iters 1000 --checkpoint-every 250 \
  --out "$OUT" > workSpace/runs/T8b/logs/postrun_validation.log 2>&1
RC=$?
set -e
echo "[watch_1k] validate rc=$RC -> $OUT"
tail -5 workSpace/runs/T8b/logs/postrun_validation.log
exit "$RC"

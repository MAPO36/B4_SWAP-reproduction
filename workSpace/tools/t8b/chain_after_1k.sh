#!/usr/bin/env bash
# After the T8b 1k smoke exits: validate it, and if PASS, run the 5-iter R3
# preflight automatically.  The 5-iter run is a short integration check, not a
# stage result; 100-iter / 10k still need explicit confirmation.
set -euo pipefail

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"

PIDFILE="${PIDFILE:-/tmp/R2_smoke_1k.pid}"
PID="$(cat "$PIDFILE")"
echo "[chain] waiting for R2 1k PID $PID"
while kill -0 "$PID" 2>/dev/null; do
  sleep 20
done
sleep 5

LOG="$(ls -t workSpace/runs/T8b/logs/R2_smoke_1k_*.log | head -1)"
VRAM="$(ls -t workSpace/runs/T8b/logs/vram_R2_smoke_1k_*.csv | head -1)"
OUT="workSpace/runs/T8b/smoke_validation_chain.json"
mkdir -p workSpace/runs/T8b/logs
python3 workSpace/tools/t8b/validate_smoke.py \
  --log "$LOG" --vram "$VRAM" \
  --ckpt-dir WMP/logs/go2_lhr_example/R2_smoke_1k \
  --expect-iters 1000 --checkpoint-every 250 \
  --out "$OUT" > workSpace/runs/T8b/logs/chain_validate.log 2>&1 || true

if ! grep -q '"status": "PASS"' "$OUT" 2>/dev/null; then
  echo "[chain] R2 1k validation did NOT pass; not starting R3. See $OUT" >&2
  exit 1
fi

echo "[chain] R2 1k PASS; starting R3 5-iter preflight"
set +e
bash workSpace/tools/t8c/run_r3_smoke.sh 5 > workSpace/runs/T8c/logs/chain_r3_smoke5.log 2>&1
RC=$?
set -e
echo "[chain] R3 5-iter rc=$RC; log=workSpace/runs/T8c/logs/chain_r3_smoke5.log"
exit "$RC"

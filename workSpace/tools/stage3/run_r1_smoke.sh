#!/bin/bash
# Stage-4 R1 SymLoss 1k smoke: 512 env x 1000 iterations on the same fixed-LHR terrain.
# (~2 h on the 4090.)  Requires: no other training running, GPU free >= 15 GiB.
# Usage:
#   nohup bash /tmp/run_r1_smoke.sh > <RUN>/logs/r1_smoke_wrapper.log 2>&1 &
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
LAMBDA_SYM=${LAMBDA_SYM:-0.05}
SYM_BETA=${SYM_BETA:-0.0}
mkdir -p "$LOG"

ts() { date '+%F %T'; }
note() { echo "[r1-smoke $(ts)] $*"; }

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg

if pgrep -f 'train_lhr.py' >/dev/null 2>&1; then
  note "ABORT: another train_lhr.py is running:"; pgrep -af 'train_lhr.py'; exit 2
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
note "GPU free=${free} MiB"
if [ "${free:-0}" -lt 15000 ]; then
  note "ABORT: need >=15000 MiB free"; exit 3
fi

note "starting R1 1k smoke: lambda_sym=$LAMBDA_SYM sym_beta=$SYM_BETA"
MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R1 \
LAMBDA_SYM="$LAMBDA_SYM" SYM_BETA="$SYM_BETA" LHR_TILT_DEG=10.0 \
TERRAIN_REPORT_DIR="$RUN/terrain_check" \
python train_lhr.py --task=go2_amp_lhr_r1 --headless --num_envs=512 --sim_device=cuda:0 \
  > "$LOG/r1_smoke.log" 2>&1
RC=$?
note "exit=$RC"
NAN=$(grep -Eic '(^|[^a-z])nan([^a-z]|$)' "$LOG/r1_smoke.log" 2>/dev/null || true)
CKPT="$WMP/logs/go2_lhr_example/R1/model_1000.pt"
NOTE=""
if [ -f "$CKPT" ]; then
  SHA=$(sha256sum "$CKPT" | cut -d' ' -f1)
else
  SHA="missing"
fi
grep -a 'SymLoss enabled\|LHR gate PASS\|starting iteration\|PASS: 1000 iterations' "$LOG/r1_smoke.log" | head -6
echo "--- first SymLoss lines ---"; grep -a 'SymLoss:' "$LOG/r1_smoke.log" | head -3
echo "--- last SymLoss lines ---"; grep -a 'SymLoss:' "$LOG/r1_smoke.log" | tail -3
echo "--- reward first/last ---"; grep -a 'Mean reward:' "$LOG/r1_smoke.log" | head -2; grep -a 'Mean reward:' "$LOG/r1_smoke.log" | tail -2

cat > "$RUN/R1_SMOKE_INFO.txt" <<TXT
R1 SymLoss 1k smoke (SWAP-lite stage 4)
date        : $(ts)
task        : go2_amp_lhr_r1 (same LHR terrain as R0-LHR, network unchanged + SymLoss)
lambda_sym  : $LAMBDA_SYM
sym_beta    : $SYM_BETA
iters       : 1000 (512 env)
log         : logs/r1_smoke.log
exit        : $RC
nan_lines   : $NAN
ckpt        : $CKPT
ckpt sha256 : $SHA
TXT
note "summary: $RUN/R1_SMOKE_INFO.txt"
if [ $RC -ne 0 ] || [ "$NAN" -ne 0 ] || [ ! -f "$CKPT" ] || ! grep -aq 'PASS: 1000 iterations' "$LOG/r1_smoke.log"; then
  note "R1 SMOKE FAILED (rc=$RC nan=$NAN ckpt=$([ -f "$CKPT" ] && echo yes || echo no))"
  exit 4
fi
note "R1 SMOKE PASS"

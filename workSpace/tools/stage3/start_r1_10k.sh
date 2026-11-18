#!/bin/bash
# Start the next training step: R1 SymLoss full 10k (512 env) on the fixed-LHR terrain.
# First backs up the R1 1k-smoke checkpoint (it would be overwritten at iter 1000).
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
R1DIR=$WMP/logs/go2_lhr_example/R1
LAMBDA=${LAMBDA_SYM:-0.05}

echo "=== now ==="; date '+%F %T'
echo "=== pre-checks ==="
if pgrep -f 'train_lhr.py' >/dev/null 2>&1; then
  echo "ABORT: train_lhr.py already running"; pgrep -af 'train_lhr.py'; exit 2
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "GPU free=${free} MiB"
if [ "${free:-0}" -lt 15000 ]; then echo "ABORT: GPU not free enough"; exit 3; fi

echo "=== backup R1 1k smoke ckpt ==="
if [ -f "$R1DIR/model_1000.pt" ]; then
  cp -f "$R1DIR/model_1000.pt" "$RUN/R1_smoke_model_1000.pt"
  sha256sum "$RUN/R1_smoke_model_1000.pt" | cut -d' ' -f1 > "$RUN/R1_smoke_model_1000.sha256"
  echo "backup: $RUN/R1_smoke_model_1000.pt sha=$(cat "$RUN/R1_smoke_model_1000.sha256")"
fi

echo "=== launch R1 10k ==="
mkdir -p "$LOG"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg
MAX_ITERS=10000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME=R1 \
LAMBDA_SYM="$LAMBDA" SYM_BETA=0.0 LHR_TILT_DEG=10.0 \
TERRAIN_REPORT_DIR="$RUN/terrain_check" \
nohup python train_lhr.py --task=go2_amp_lhr_r1 --headless --num_envs=512 --sim_device=cuda:0 \
  > "$LOG/r1_10k.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG/r1_10k.pid"
echo "R1 10k pid=$PID (lambda_sym=$LAMBDA)"

for i in $(seq 1 18); do
  sleep 10
  echo "--- t=${i}0s ---"
  tail -3 "$LOG/r1_10k.log" 2>/dev/null
  if grep -aq 'starting iteration 0' "$LOG/r1_10k.log" 2>/dev/null; then
    echo "STARTED ok"; break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "PROCESS DIED; log tail:"; tail -40 "$LOG/r1_10k.log"; break
  fi
done
echo "=== procs ==="
ps -eo pid,ppid,tty,etime,args | grep -E 'train_lhr' | grep -v grep || echo none
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
echo "=== key lines ==="
grep -a 'SymLoss enabled\|LHR gate PASS\|starting iteration\|Learning iteration' "$LOG/r1_10k.log" 2>/dev/null | head -6

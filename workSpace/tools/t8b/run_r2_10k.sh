#!/usr/bin/env bash
# Launch the R2 10k run (equivariant world model + plain actor/critic).
# Long run: explicit user approval is required; refuses unless CONFIRM=YES.
set -euo pipefail

if [[ "${CONFIRM:-}" != "YES" ]]; then
  echo "[r2-10k] REFUSED: long training needs explicit user approval." >&2
  echo "[r2-10k] re-run with: CONFIRM=YES bash $0" >&2
  exit 2
fi

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"

if pgrep -af "python .*train_lhr.py" | grep -v "run_r2_10k" | grep -q .; then
  echo "[r2-10k] ERROR: another train_lhr.py is running; single-GPU rule." >&2
  pgrep -af "python .*train_lhr.py" >&2 || true
  exit 1
fi

RUN=R2
LOGDIR="workSpace/runs/R2/logs"
mkdir -p "$LOGDIR"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="$LOGDIR/${RUN}_10k_${TS}.log"
VRAM="$LOGDIR/vram_${RUN}_10k_${TS}.csv"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd WMP
export PYTHONPATH="$PWD"

nohup bash -c 'while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits >> "$1"; sleep 5; done' _ "$SWAP_ROOT/$VRAM" >/dev/null 2>&1 &
echo $! > /tmp/R2_vram_monitor.pid

MAX_ITERS=10000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME="$RUN" \
  TERRAIN_REPORT_DIR="$SWAP_ROOT/workSpace/runs/R2/terrain_10k_${TS}" \
  nohup python train_lhr.py --task=go2_amp_lhr_r2 --headless --num_envs=512 --sim_device=cuda:0 \
  > "$SWAP_ROOT/$LOG" 2>&1 &
PID=$!
echo "$PID" > /tmp/R2_10k.pid

echo "[r2-10k] started PID=$PID"
echo "[r2-10k] log=$SWAP_ROOT/$LOG"
echo "[r2-10k] vram=$SWAP_ROOT/$VRAM"
echo "[r2-10k] monitor: tail -f $SWAP_ROOT/$LOG"

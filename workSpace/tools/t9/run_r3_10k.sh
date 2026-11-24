#!/usr/bin/env bash
# Launch the R3 10k run (R2 world model + SE-MLP actor/critic).
#
# Long run: per AGENTS.md §3, it must be explicitly confirmed by the user.
# The script refuses unless CONFIRM=YES is set.
#
#   CONFIRM=YES bash workSpace/tools/t9/run_r3_10k.sh
#
# It backgrounds the trainer and prints the PID / log / monitor command.
set -euo pipefail

if [[ "${CONFIRM:-}" != "YES" ]]; then
  echo "[r3-10k] REFUSED: long training needs explicit user approval." >&2
  echo "[r3-10k] re-run with: CONFIRM=YES bash $0" >&2
  exit 2
fi

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"

if pgrep -af "python .*train_lhr.py" | grep -v "run_r3_10k" | grep -q .; then
  echo "[r3-10k] ERROR: another train_lhr.py is running; single-GPU rule." >&2
  pgrep -af "python .*train_lhr.py" >&2 || true
  exit 1
fi

RUN=R3
LOGDIR="workSpace/runs/R3/logs"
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
echo $! > /tmp/R3_vram_monitor.pid

MAX_ITERS=10000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME="$RUN" \
  TERRAIN_REPORT_DIR="$SWAP_ROOT/workSpace/runs/R3/terrain_10k_${TS}" \
  nohup python train_lhr.py --task=go2_amp_lhr_r3 --headless --num_envs=512 --sim_device=cuda:0 \
  > "$SWAP_ROOT/$LOG" 2>&1 &
PID=$!
echo "$PID" > /tmp/R3_10k.pid

echo "[r3-10k] started PID=$PID"
echo "[r3-10k] log=$SWAP_ROOT/$LOG"
echo "[r3-10k] vram=$SWAP_ROOT/$VRAM"
echo "[r3-10k] monitor: tail -f $SWAP_ROOT/$LOG"

#!/usr/bin/env bash
# Run a short R3 (SE-MLP actor/critic) smoke and validate it.
#
#   bash workSpace/tools/t8c/run_r3_smoke.sh 5
#   bash workSpace/tools/t8c/run_r3_smoke.sh 100
#   DRY_RUN=1 bash workSpace/tools/t8c/run_r3_smoke.sh 100
#
# Refuses to start if another train_lhr.py is running (single-GPU rule).
set -euo pipefail

ITERS="${1:-5}"
if [[ "$ITERS" != "5" && "$ITERS" != "100" ]]; then
  echo "usage: $0 {5|100}" >&2
  exit 2
fi
SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"

RUN="R3_smoke${ITERS}"
if [[ -n "${SAVE_INTERVAL:-}" ]]; then
  SAVE="$SAVE_INTERVAL"
elif [[ "$ITERS" == "5" ]]; then
  SAVE=5
else
  SAVE=50
fi
LOGDIR="workSpace/runs/T8c/logs"
mkdir -p "$LOGDIR"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="$LOGDIR/${RUN}_${TS}.log"
VRAM="$LOGDIR/vram_${RUN}_${TS}.csv"
CKPT_DIR="WMP/logs/go2_lhr_example/$RUN"
TERRAIN_DIR="workSpace/runs/T8c/terrain_${RUN}_${TS}"
CMD=(python train_lhr.py --task=go2_amp_lhr_r3 --headless --num_envs=512 --sim_device=cuda:0)

echo "[r3-smoke] run=$RUN iters=$ITERS save=$SAVE"
echo "[r3-smoke] log=$LOG"
echo "[r3-smoke] vram=$VRAM"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "[r3-smoke] DRY_RUN: would run ${CMD[*]}"
  echo "[r3-smoke] DRY_RUN: ckpt_dir=$CKPT_DIR terrain_dir=$TERRAIN_DIR"
  exit 0
fi

if pgrep -af "python .*train_lhr.py" | grep -v "run_r3_smoke" | grep -q .; then
  echo "[r3-smoke] ERROR: another train_lhr.py is running; single-GPU rule." >&2
  pgrep -af "python .*train_lhr.py" >&2 || true
  exit 1
fi

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd WMP
export PYTHONPATH="$PWD"

# Sample VRAM for the whole run.
nohup bash -c 'while true; do nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits >> "$1"; sleep 5; done' _ "$SWAP_ROOT/$VRAM" >/dev/null 2>&1 &
VPID=$!
cleanup() { kill "$VPID" 2>/dev/null || true; }
trap cleanup EXIT

set +e
MAX_ITERS="$ITERS" MAX_ENVS=512 SAVE_INTERVAL="$SAVE" RUN_NAME="$RUN" \
  TERRAIN_REPORT_DIR="$SWAP_ROOT/$TERRAIN_DIR" \
  "${CMD[@]}" 2>&1 | tee "$SWAP_ROOT/$LOG"
RC=${PIPESTATUS[0]}
set -e
echo "[r3-smoke] training rc=$RC"

python3 "$SWAP_ROOT/workSpace/tools/t8b/validate_smoke.py" \
  --log "$SWAP_ROOT/$LOG" --vram "$SWAP_ROOT/$VRAM" \
  --ckpt-dir "$SWAP_ROOT/$CKPT_DIR" \
  --expect-iters "$ITERS" --checkpoint-every "$SAVE" \
  --expect-policy ActorCriticWMPSE \
  --out "$SWAP_ROOT/workSpace/runs/T8c/${RUN}_validation.json"
exit "$RC"

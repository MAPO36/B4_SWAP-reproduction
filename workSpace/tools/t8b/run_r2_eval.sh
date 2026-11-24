#!/usr/bin/env bash
# Run the 18-cell LHR/RHL evaluation + 6 videos for R2 (10k checkpoint).
set -euo pipefail

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"
CKPT="WMP/logs/go2_lhr_example/R2/model_10000.pt"
if [[ ! -f "$CKPT" ]]; then
  echo "[r2-eval] missing checkpoint: $CKPT" >&2
  exit 1
fi
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ "${FREE:-0}" -lt 4000 ]]; then
  echo "[r2-eval] need >=4000 MiB free, have ${FREE} MiB" >&2
  exit 3
fi

RUNROOT="$SWAP_ROOT/workSpace/runs/R2"
mkdir -p "$RUNROOT"
echo "[r2-eval] root=$RUNROOT ckpt=$CKPT free=${FREE}MiB"

TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 \
  RUNROOT="$RUNROOT" RUN="$RUNROOT" \
  bash workSpace/tools/stage3/run_eval_cells_only.sh

set +e
TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 \
  RUNROOT="$RUNROOT" RUN="$RUNROOT" \
  bash workSpace/tools/stage3/run_videos_for_condition.sh
VRC=$?
set -e
if [[ $VRC -ne 0 ]]; then
  echo "[r2-eval] WARN: video rc=$VRC (eval cells succeeded; continuing)" >&2
fi

echo "[r2-eval] DONE: $RUNROOT/eval_r2_summary and $RUNROOT/videos_r2"

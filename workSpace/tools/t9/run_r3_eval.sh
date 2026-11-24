#!/usr/bin/env bash
# Run the 18-cell LHR/RHL evaluation + 6 videos for R3 (10k checkpoint).
#
#   bash workSpace/tools/t9/run_r3_eval.sh
#
# Requires WMP/logs/go2_lhr_example/R3/model_10000.pt and >=4 GB free VRAM.
set -euo pipefail

SWAP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SWAP_ROOT"
CKPT="WMP/logs/go2_lhr_example/R3/model_10000.pt"
if [[ ! -f "$CKPT" ]]; then
  echo "[r3-eval] missing checkpoint: $CKPT" >&2
  exit 1
fi
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
if [[ "${FREE:-0}" -lt 4000 ]]; then
  echo "[r3-eval] need >=4000 MiB free, have ${FREE} MiB" >&2
  exit 3
fi

RUNROOT="$SWAP_ROOT/workSpace/runs/R3"
mkdir -p "$RUNROOT"
echo "[r3-eval] root=$RUNROOT ckpt=$CKPT free=${FREE}MiB"

TASK=go2_amp_lhr_r3 CONDITION=R3 LOAD_RUN=R3 CKPT_ITER=10000 TAG=r3 \
  RUNROOT="$RUNROOT" RUN="$RUNROOT" \
  bash workSpace/tools/stage3/run_eval_cells_only.sh

set +e
TASK=go2_amp_lhr_r3 CONDITION=R3 LOAD_RUN=R3 CKPT_ITER=10000 TAG=r3 \
  RUNROOT="$RUNROOT" RUN="$RUNROOT" \
  bash workSpace/tools/stage3/run_videos_for_condition.sh
VRC=$?
set -e
if [[ $VRC -ne 0 ]]; then
  echo "[r3-eval] WARN: video rc=$VRC (eval cells succeeded; continuing)" >&2
fi

echo "[r3-eval] DONE: $RUNROOT/eval_r3_summary and $RUNROOT/videos_r3"

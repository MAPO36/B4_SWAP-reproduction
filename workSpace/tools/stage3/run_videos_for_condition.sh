#!/bin/bash
# Record 6 videos (3 families x 2 directions at level 2) for one checkpoint, then make GIFs.
set -uo pipefail
# SWAP-lite T8: the world-model architecture is selected by the *task* name
# (R0-LHR/R1 -> go2_amp_lhr[_r1]; R2 -> go2_amp_lhr_r2).  Default keeps the
# original behaviour so R0/R1 evaluations stay reproducible.
TASK="${TASK:-go2_amp_lhr}"
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=${RUN:-$SWAP/workSpace/runs/R0_LHR}
RUNROOT=${RUNROOT:-$RUN}
CONDITION=${CONDITION:-R0-LHR}
LOAD_RUN=${LOAD_RUN:-R0_LHR}
CKPT_ITER=${CKPT_ITER:-10000}
TAG=${TAG:-r0_lhr}
VIDDIR=${VIDDIR:-$RUNROOT/videos_${TAG}}
LOG=$RUNROOT/logs
mkdir -p "$VIDDIR" "$LOG" "$RUNROOT/videos"
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg
export DISPLAY=:1
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[videos $(date '+%T')] $CONDITION root=$RUNROOT free=${free}MiB" | tee -a "$LOG/videos_${TAG}.log"
if [ "${free:-0}" -lt 4000 ]; then echo "ABORT: not enough GPU memory" | tee -a "$LOG/videos_${TAG}.log"; exit 3; fi

RC=0
for fam in box stair gap; do
  for dir in LHR RHL; do
    label="video_${CONDITION}_${fam}_L2_${dir}"
    out="$VIDDIR/$label"; mkdir -p "$out"
    t0=$(date +%s)
    FAMILY="$fam" LEVEL=2 DIRECTION="$dir" TRIALS=1 STEPS=1001 RECORD_FRAMES=1 FRAME_EVERY=2 \
      CAMERA_MODE=follow TERRAIN_SEED=1 CONDITION="$CONDITION" LOAD_EXPERIMENT=go2_lhr_example \
      LOAD_RUN="$LOAD_RUN" CKPT_ITER="$CKPT_ITER" LHR_TILT_DEG=10.0 OUT_DIR="$out" RUN_LABEL="$label" \
      python legged_gym/scripts/eval_lhr.py --task="$TASK" --sim_device=cuda:0 \
      > "$out/run.log" 2>&1
    rc=$?
    n=$(ls "$out/frames" 2>/dev/null | wc -l)
    echo "[videos $(date '+%T')] $label rc=$rc frames=$n ($(( $(date +%s) - t0 ))s)" | tee -a "$LOG/videos_${TAG}.log"
    [ $rc -ne 0 ] && RC=1
  done
done

python3 "$SWAP/workSpace/tools/stage3/make_gifs.py" --videos-dir "$VIDDIR" --num-frames 60 --fps 10 \
  >> "$LOG/videos_${TAG}.log" 2>&1 || echo "[videos] gif WARN" | tee -a "$LOG/videos_${TAG}.log"
for g in "$VIDDIR"/*.gif; do
  [ -f "$g" ] && cp -f "$g" "$RUNROOT/videos/${TAG}_$(basename "$g")"
done
echo "[videos $(date '+%T')] DONE rc=$RC dir=$VIDDIR" | tee -a "$LOG/videos_${TAG}.log"
exit $RC

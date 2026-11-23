#!/bin/bash
# Run the 18-cell LHR/RHL evaluation for one checkpoint, then aggregate+figures.
# RUNROOT controls where aggregate outputs/summaries go (R0 vs R1 run dirs are separate).
set -uo pipefail
# SWAP-lite T8: the world-model architecture is selected by the *task* name
# (R0-LHR/R1 -> go2_amp_lhr[_r1]; R2 -> go2_amp_lhr_r2).  Default keeps the
# original behaviour so R0/R1 evaluations stay reproducible.
TASK="${TASK:-go2_amp_lhr}"
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=${RUN:-$SWAP/workSpace/runs/R0_LHR}
WMP=$SWAP/WMP
RUNROOT=${RUNROOT:-$RUN}
LOG=$RUNROOT/logs
CONDITION=${CONDITION:-R0-LHR}
LOAD_RUN=${LOAD_RUN:-R0_LHR}
LOAD_EXPERIMENT=${LOAD_EXPERIMENT:-go2_lhr_example}
CKPT_ITER=${CKPT_ITER:-10000}
TRIALS=${TRIALS:-200}
EVAL_DIR=${EVAL_DIR:-$RUNROOT/eval}
TAG=${TAG:-r0_lhr}
TRAIN_LOG=${TRAIN_LOG:-}
MEASURE_SYM=${MEASURE_SYM:-1}
SYM_EVERY=${SYM_EVERY:-50}
LOGF=$LOG/eval_${TAG}.log
PROG=$LOG/eval_${TAG}_progress.txt
mkdir -p "$EVAL_DIR" "$LOG"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[eval $(date '+%F %T')] root=$RUNROOT condition=$CONDITION free=${free}MiB" | tee -a "$LOGF"
if [ "${free:-0}" -lt 4000 ]; then echo "ABORT: need >=4000 MiB free" | tee -a "$LOGF"; exit 3; fi

rc_all=0
for fam in box stair gap; do
  for lvl in 1 2 3; do
    for dir in LHR RHL; do
      label="${CONDITION}_${fam}_L${lvl}_${dir}"
      out="$EVAL_DIR/$label"
      mkdir -p "$out"
      t0=$(date +%s)
      FAMILY="$fam" LEVEL="$lvl" DIRECTION="$dir" TRIALS="$TRIALS" TERRAIN_SEED=1 \
        MEASURE_SYM="$MEASURE_SYM" SYM_EVERY="$SYM_EVERY" \
        CONDITION="$CONDITION" LOAD_EXPERIMENT="$LOAD_EXPERIMENT" LOAD_RUN="$LOAD_RUN" \
        CKPT_ITER="$CKPT_ITER" LHR_TILT_DEG=10.0 OUT_DIR="$out" RUN_LABEL="$label" \
        python legged_gym/scripts/eval_lhr.py --task="$TASK" --headless --sim_device=cuda:0 \
        > "$out/run.log" 2>&1
      rc=$?
      t1=$(date +%s)
      if [ $rc -eq 0 ] && [ -f "$out/summary.json" ]; then
        echo "[eval $(date '+%T')] OK   $label ($((t1-t0))s)" | tee -a "$PROG"
      else
        rc_all=1
        echo "[eval $(date '+%T')] FAIL $label rc=$rc ($((t1-t0))s) -> $out/run.log" | tee -a "$PROG"
      fi
    done
  done
done

echo "[eval $(date '+%T')] aggregate $RUNROOT" | tee -a "$PROG"
if [ -n "$TRAIN_LOG" ] && [ -f "$TRAIN_LOG" ]; then
  python "$SWAP/workSpace/tools/stage3/aggregate_lhr.py" --run-dir "$RUNROOT" --condition "$CONDITION" \
    --train-log "$TRAIN_LOG" >> "$PROG" 2>&1 || echo "aggregate WARN" | tee -a "$PROG"
else
  python "$SWAP/workSpace/tools/stage3/aggregate_lhr.py" --run-dir "$RUNROOT" --condition "$CONDITION" \
    >> "$PROG" 2>&1 || echo "aggregate WARN" | tee -a "$PROG"
fi
python "$SWAP/workSpace/tools/stage3/make_lhr_figures.py" --run-dir "$RUNROOT" >> "$PROG" 2>&1 || echo "figures WARN" | tee -a "$PROG"

mkdir -p "$RUNROOT/eval_${TAG}_summary" "$RUNROOT/eval_${TAG}_summary/figures"
for f in metrics.csv lhr_rhl_pairs.csv by_family.csv by_level.csv overall.csv checks.json manifest.json aggregate_report.md; do
  [ -f "$RUNROOT/$f" ] && cp -f "$RUNROOT/$f" "$RUNROOT/eval_${TAG}_summary/$f"
done
cp -f "$RUNROOT"/figures/*.png "$RUNROOT/eval_${TAG}_summary/figures/" 2>/dev/null || true
echo "[eval $(date '+%T')] DONE rc_all=$rc_all summary=$RUNROOT/eval_${TAG}_summary" | tee -a "$PROG"
exit "$rc_all"

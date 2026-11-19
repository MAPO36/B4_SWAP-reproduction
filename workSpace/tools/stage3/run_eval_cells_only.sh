#!/bin/bash
# Run the 18-cell LHR/RHL evaluation for one checkpoint (no video cells), then aggregate+figures.
# Usage: CONDITION=R0-LHR LOAD_RUN=R0_LHR bash run_eval_cells_only.sh
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
WMP=$SWAP/WMP
LOG=$RUN/logs
CONDITION=${CONDITION:-R0-LHR}
LOAD_RUN=${LOAD_RUN:-R0_LHR}
LOAD_EXPERIMENT=${LOAD_EXPERIMENT:-go2_lhr_example}
CKPT_ITER=${CKPT_ITER:--1}
TRIALS=${TRIALS:-200}
MEASURE_SYM=${MEASURE_SYM:-1}
SYM_EVERY=${SYM_EVERY:-50}
EVAL_DIR=${EVAL_DIR:-$RUN/eval}
TAG=${TAG:-r0_lhr}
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
echo "[eval $(date '+%F %T')] GPU free=${free} MiB; condition=$CONDITION load_run=$LOAD_RUN" | tee -a "$LOGF"
if [ "${free:-0}" -lt 4000 ]; then echo "ABORT: need >=4000 MiB free" | tee -a "$LOGF"; exit 3; fi

rc_all=0
for fam in box stair gap; do
  for lvl in 1 2 3; do
    for dir in LHR RHL; do
      label="${CONDITION}_${fam}_L${lvl}_${dir}"
      out="$EVAL_DIR/$label"
      mkdir -p "$out"
      t0=$(date +%s)
      FAMILY="$fam" LEVEL="$lvl" DIRECTION="$dir" TRIALS="$TRIALS" TERRAIN_SEED=1 MEASURE_SYM="$MEASURE_SYM" SYM_EVERY="$SYM_EVERY" \
        CONDITION="$CONDITION" LOAD_EXPERIMENT="$LOAD_EXPERIMENT" LOAD_RUN="$LOAD_RUN" \
        CKPT_ITER="$CKPT_ITER" LHR_TILT_DEG=10.0 OUT_DIR="$out" RUN_LABEL="$label" \
        python legged_gym/scripts/eval_lhr.py --task=go2_amp_lhr --headless --sim_device=cuda:0 \
        > "$out/run.log" 2>&1
      rc=$?
      t1=$(date +%s)
      if [ $rc -eq 0 ] && [ -f "$out/summary.json" ]; then
        echo "[eval $(date '+%T')] OK   $label  ($((t1-t0))s)" | tee -a "$PROG"
      else
        rc_all=1
        echo "[eval $(date '+%T')] FAIL $label rc=$rc ($((t1-t0))s) -> $out/run.log" | tee -a "$PROG"
      fi
    done
  done
done
echo "[eval $(date '+%T')] cells done rc_all=$rc_all" | tee -a "$PROG"

python "$SWAP/workSpace/tools/stage3/aggregate_lhr.py" --run-dir "$RUN" --condition "$CONDITION" \
  --train-log "$LOG/resume9000.log" >> "$PROG" 2>&1 || echo "aggregate WARN" | tee -a "$PROG"
python "$SWAP/workSpace/tools/stage3/make_lhr_figures.py" --run-dir "$RUN" >> "$PROG" 2>&1 || echo "figures WARN" | tee -a "$PROG"

mkdir -p "$RUN/eval_${TAG}_summary" "$RUN/eval_${TAG}_summary/figures"
for f in metrics.csv lhr_rhl_pairs.csv by_family.csv by_level.csv overall.csv checks.json manifest.json aggregate_report.md; do
  [ -f "$RUN/$f" ] && cp -f "$RUN/$f" "$RUN/eval_${TAG}_summary/$f"
done
cp -f "$RUN"/figures/*.png "$RUN/eval_${TAG}_summary/figures/" 2>/dev/null || true
echo "[eval $(date '+%T')] DONE rc_all=$rc_all summary=$RUN/eval_${TAG}_summary" | tee -a "$PROG"
exit "$rc_all"

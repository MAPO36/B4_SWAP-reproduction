#!/bin/bash
# T6 pipeline (separate run dirs):
#   R0-LHR/  -> R0 only        R1/ -> R1 only        T6/ -> comparison + package build
# Waits for R1 10k, moves R1 artifacts out of R0 dir, runs both 18-cell evals + videos,
# aggregates, compares, packages Materials/SWAP-lite/T6, updates STATUS/logs and commits.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
R0=$SWAP/workSpace/runs/R0_LHR
R1=$SWAP/workSpace/runs/R1
T6=$SWAP/workSpace/runs/T6
TOOLS=$SWAP/workSpace/tools/stage3
T6LOG=$T6/logs/t6_pipeline.log
STATUS=$T6/T6_PIPELINE_STATUS.txt
mkdir -p "$R0/logs" "$R1/logs" "$R1/seed0" "$R1/terrain_check" "$T6/logs"
ts() { date '+%F %T'; }
note() { echo "[t6 $(ts)] $*" | tee -a "$T6LOG"; }

# parent-level python calls (compare/figures/package) need the conda env active
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$WMP"

note "ARMED: waiting for R1 10k (model_10000 + PASS line in $R0/logs/r1_10k.log)"
for i in $(seq 1 420); do
  if [ -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" ] && \
     grep -aq 'PASS: 10000 iterations completed' "$R0/logs/r1_10k.log" 2>/dev/null; then
    note "R1 10k finished"; break
  fi
  sleep 60
done
if [ ! -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" ]; then
  note "ABORT: model_10000.pt missing"; tail -20 "$R0/logs/r1_10k.log" 2>/dev/null | tee -a "$T6LOG"; exit 2
fi
for i in $(seq 1 40); do pgrep -f 'train_lhr.py' >/dev/null 2>&1 || break; sleep 15; done
note "training stopped: $(pgrep -af train_lhr.py || echo yes)"

note "move R1 artifacts out of the R0 run dir"
[ -f "$R0/logs/t6_pipeline.log" ] && mv -f "$R0/logs/t6_pipeline.log" "$T6/logs/t6_pipeline_prev.log" 2>/dev/null || true
cp -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" "$R1/seed0/R1_model_10000.pt"
sha256sum "$R1/seed0/R1_model_10000.pt" | cut -d' ' -f1 > "$R1/seed0/R1_model_10000.sha256"
mv -f "$R0/logs/r1_10k.log" "$R1/logs/" 2>/dev/null || true
mv -f "$R0/logs/r1_smoke.log" "$R1/logs/" 2>/dev/null || true
mv -f "$R0/logs/r1_10k.pid" "$R1/logs/" 2>/dev/null || true
mv -f "$R0/logs/r1_smoke_wrapper.log" "$R1/logs/" 2>/dev/null || true
mv -f "$R0/R1_smoke_model_1000.pt" "$R1/" 2>/dev/null || true
mv -f "$R0/R1_smoke_model_1000.sha256" "$R1/" 2>/dev/null || true
mv -f "$R0/R1_SMOKE_INFO.txt" "$R1/" 2>/dev/null || true
mv -f "$R0/terrain_check/train_R1_"* "$R1/terrain_check/" 2>/dev/null || true
note "R1 ckpt sha=$(cat "$R1/seed0/R1_model_10000.sha256")"

note "=== R0-LHR 18-cell eval ==="
CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr MEASURE_SYM=1 SYM_EVERY=50 \
  RUNROOT="$R0" TRAIN_LOG="$R0/logs/resume9000.log" \
  bash "$TOOLS/run_eval_cells_only.sh" >> "$T6LOG" 2>&1
RC0=$?; note "R0 eval exit=$RC0"

note "=== R1 18-cell eval ==="
CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 MEASURE_SYM=1 SYM_EVERY=50 \
  RUNROOT="$R1" EVAL_DIR="$R1/eval" TRAIN_LOG="$R1/logs/r1_10k.log" \
  bash "$TOOLS/run_eval_cells_only.sh" >> "$T6LOG" 2>&1
RC1=$?; note "R1 eval exit=$RC1"

note "=== videos R0 ==="
CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr RUNROOT="$R0" \
  bash "$TOOLS/run_videos_for_condition.sh" >> "$T6LOG" 2>&1
V0=$?; note "R0 videos rc=$V0"
note "=== videos R1 ==="
CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 RUNROOT="$R1" \
  bash "$TOOLS/run_videos_for_condition.sh" >> "$T6LOG" 2>&1
V1=$?; note "R1 videos rc=$V1"

note "=== re-aggregate (include videos in manifest) ==="
python "$TOOLS/aggregate_lhr.py" --run-dir "$R0" --condition R0-LHR --train-log "$R0/logs/resume9000.log" >> "$T6LOG" 2>&1 || true
python "$TOOLS/aggregate_lhr.py" --run-dir "$R1" --condition R1 --train-log "$R1/logs/r1_10k.log" >> "$T6LOG" 2>&1 || true
cp -f "$R0"/{metrics.csv,lhr_rhl_pairs.csv,by_family.csv,by_level.csv,overall.csv,checks.json,manifest.json,aggregate_report.md} "$R0/eval_r0_lhr_summary/" 2>/dev/null || true
cp -f "$R1"/{metrics.csv,lhr_rhl_pairs.csv,by_family.csv,by_level.csv,overall.csv,checks.json,manifest.json,aggregate_report.md} "$R1/eval_r1_summary/" 2>/dev/null || true

note "=== compare R0 vs R1 (T6 dir) ==="
python "$TOOLS/compare_r0_r1.py" --r0-dir "$R0/eval_r0_lhr_summary" --r1-dir "$R1/eval_r1_summary" --out-dir "$T6" >> "$T6LOG" 2>&1
CMP=$?; note "compare rc=$CMP"
python "$TOOLS/make_compare_figure.py" --run-dir "$T6" >> "$T6LOG" 2>&1 || note "compare figures WARN"

{
  echo "T6 pipeline status"
  echo "date: $(ts)"
  echo "R0 dir: $R0"
  echo "R1 dir: $R1"
  echo "T6 dir: $T6"
  echo "r1_ckpt: $R1/seed0/R1_model_10000.pt"
  echo "r1_ckpt_sha256: $(cat "$R1/seed0/R1_model_10000.sha256" 2>/dev/null)"
  echo "r0_eval_rc: $RC0"; echo "r1_eval_rc: $RC1"; echo "compare_rc: $CMP"
  echo "r0_videos_rc: $V0"; echo "r1_videos_rc: $V1"
  echo "r0_summary: $R0/eval_r0_lhr_summary"
  echo "r1_summary: $R1/eval_r1_summary"
  echo "compare_md: $T6/compare_R0_R1.md"
  echo "videos: $R0/videos + $R1/videos"
  echo "materials: /home/ubuntu/B4_2025/Materials/SWAP-lite/T6"
} > "$STATUS"
cat "$STATUS" | tee -a "$T6LOG"

note "=== materials package ==="
if [ -f "$T6/compare_R0_R1.json" ]; then
  python "$TOOLS/package_t6.py" --r0-dir "$R0" --r1-dir "$R1" --stage-dir "$T6" \
    --materials /home/ubuntu/B4_2025/Materials/SWAP-lite/T6 >> "$T6LOG" 2>&1
  PKG=$?; note "package rc=$PKG"
  bash "$TOOLS/finalize_t6.sh" >> "$T6LOG" 2>&1
  note "finalize rc=$?"
else
  note "WARN: compare_R0_R1.json missing; skip package/finalize"
fi
note "DONE rc0=$RC0 rc1=$RC1 cmp=$CMP v0=$V0 v1=$V1"

#!/bin/bash
# T6 pipeline: wait for R1 10k -> 18-cell evals (R0, R1) -> videos/GIFs -> figures -> Materials/SE/T6
# -> STATUS/logs/commit.  Launched detached; log: logs/t6_pipeline.log
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
TOOLS=$SWAP/workSpace/tools/stage3
T6LOG=$LOG/t6_pipeline.log
mkdir -p "$LOG" "$RUN/seed0"
ts() { date '+%F %T'; }
note() { echo "[t6 $(ts)] $*" | tee -a "$T6LOG"; }

note "ARMED: waiting for R1 10k (model_10000 + PASS line)"
for i in $(seq 1 420); do
  if [ -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" ] && \
     grep -aq 'PASS: 10000 iterations completed' "$LOG/r1_10k.log" 2>/dev/null; then
    note "R1 10k finished"; break
  fi
  sleep 60
done
if [ ! -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" ]; then
  note "ABORT: model_10000.pt missing"; tail -20 "$LOG/r1_10k.log" | tee -a "$T6LOG"; exit 2
fi
for i in $(seq 1 40); do pgrep -f 'train_lhr.py' >/dev/null 2>&1 || break; sleep 15; done
note "training stopped: $(pgrep -af train_lhr.py || echo yes)"

note "backup R1 final ckpt"
cp -f "$WMP/logs/go2_lhr_example/R1/model_10000.pt" "$RUN/seed0/R1_model_10000.pt"
sha256sum "$RUN/seed0/R1_model_10000.pt" | cut -d' ' -f1 > "$RUN/seed0/R1_model_10000.sha256"
note "R1 ckpt sha=$(cat "$RUN/seed0/R1_model_10000.sha256")"

note "=== R0-LHR 18-cell eval ==="
CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr MEASURE_SYM=1 SYM_EVERY=50 \
  bash "$TOOLS/run_eval_cells_only.sh" >> "$LOG/t6_r0_eval.log" 2>&1
RC0=$?; note "R0 eval exit=$RC0"

note "=== R1 18-cell eval ==="
CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 MEASURE_SYM=1 SYM_EVERY=50 \
  bash "$TOOLS/run_eval_cells_only.sh" >> "$LOG/t6_r1_eval.log" 2>&1
RC1=$?; note "R1 eval exit=$RC1"

note "=== compare R0 vs R1 ==="
python "$TOOLS/compare_r0_r1.py" --run-dir "$RUN" >> "$T6LOG" 2>&1
CMP=$?; note "compare rc=$CMP"

note "=== R0 videos (6) ==="
CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr \
  bash "$TOOLS/run_videos_for_condition.sh" >> "$LOG/t6_r0_videos.log" 2>&1
V0=$?; note "R0 videos rc=$V0"

note "=== R1 videos (6) ==="
CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 \
  bash "$TOOLS/run_videos_for_condition.sh" >> "$LOG/t6_r1_videos.log" 2>&1
V1=$?; note "R1 videos rc=$V1"

note "=== compare figures ==="
python "$TOOLS/make_compare_figure.py" --run-dir "$RUN" >> "$T6LOG" 2>&1 || note "figures WARN"

{
  echo "T6 pipeline status"
  echo "date: $(ts)"
  echo "r1_ckpt: $RUN/seed0/R1_model_10000.pt"
  echo "r1_ckpt_sha256: $(cat "$RUN/seed0/R1_model_10000.sha256" 2>/dev/null)"
  echo "r0_eval_rc: $RC0"; echo "r1_eval_rc: $RC1"; echo "compare_rc: $CMP"
  echo "r0_videos_rc: $V0"; echo "r1_videos_rc: $V1"
  echo "r0_summary: $RUN/eval_r0_lhr_summary"; echo "r1_summary: $RUN/eval_r1_summary"
  echo "compare_md: $RUN/compare_R0_R1.md"
  echo "videos: $RUN/videos"
  echo "materials: /home/ubuntu/B4_2025/Materials/SE/T6"
} > "$RUN/T6_PIPELINE_STATUS.txt"
cat "$RUN/T6_PIPELINE_STATUS.txt" | tee -a "$T6LOG"

note "=== materials package ==="
if [ -f "$RUN/compare_R0_R1.json" ]; then
  python "$TOOLS/package_t6.py" --run-dir "$RUN" --materials /home/ubuntu/B4_2025/Materials/SE/T6 >> "$T6LOG" 2>&1
  PKG=$?; note "package rc=$PKG"
  note "=== finalize STATUS/logs/commit ==="
  bash "$TOOLS/finalize_t6.sh" >> "$T6LOG" 2>&1
  note "finalize rc=$?"
else
  note "WARN: compare_R0_R1.json missing; skip package/finalize"
fi
note "DONE rc0=$RC0 rc1=$RC1 cmp=$CMP v0=$V0 v1=$V1"

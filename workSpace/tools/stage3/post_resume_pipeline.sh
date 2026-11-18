#!/bin/bash
# Post-resume pipeline: wait for R0-LHR resume to finish, verify, then run the R1 1k smoke.
# Launched detached; logs to <RUN>/logs/post_resume.log.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
PIPE=$LOG/post_resume.log
mkdir -p "$LOG"
ts() { date '+%F %T'; }
note() { echo "[pipeline $(ts)] $*" | tee -a "$PIPE"; }

note "ARMED: waiting for R0-LHR resume (model_10000.pt) before R1 1k smoke"

# 1) wait up to 4 h for the resume to produce seed0/model_10000.pt
for i in $(seq 1 240); do
  if [ -f "$RUN/seed0/model_10000.pt" ]; then
    note "found seed0/model_10000.pt after ${i} min"
    break
  fi
  if ! pgrep -f 'resume_r0_lhr.sh' >/dev/null 2>&1 && ! pgrep -f 'train_lhr.py' >/dev/null 2>&1; then
    note "ERROR: resume process gone but seed0/model_10000.pt missing"
    tail -20 "$LOG/resume9000.log" 2>/dev/null | tee -a "$PIPE"
    note "PIPELINE ABORT (resume failed)"
    exit 2
  fi
  sleep 60
done
if [ ! -f "$RUN/seed0/model_10000.pt" ]; then
  note "ERROR: timeout waiting for resume (4 h)"
  exit 3
fi

# 2) verify resume result
note "resume ckpt: $(ls -la "$RUN/seed0/model_10000.pt")"
note "resume sha: $(cat "$RUN/seed0/model_10000.sha256" 2>/dev/null)"
grep -a 'PASS: 1000 iterations completed' "$LOG/resume9000.log" | tail -1 | tee -a "$PIPE" || note "WARN: no PASS line in resume log"
grep -a 'SymLoss' "$LOG/resume9000.log" | head -2 | tee -a "$PIPE" || true

# 3) launch the R1 1k smoke (it has its own GPU guard)
note "launching R1 1k smoke"
nohup bash /tmp/run_r1_smoke.sh > "$LOG/r1_smoke_wrapper.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG/r1_smoke.pid"
note "R1 smoke wrapper pid=$PID; waiting..."
wait "$PID"
RC=$?
note "R1 smoke finished rc=$RC; wrapper tail:"
tail -20 "$LOG/r1_smoke_wrapper.log" 2>/dev/null | tee -a "$PIPE"
{
  echo "post-resume pipeline status"
  echo "date: $(ts)"
  echo "resume_ckpt: $RUN/seed0/model_10000.pt"
  echo "resume_sha256: $(cat "$RUN/seed0/model_10000.sha256" 2>/dev/null)"
  echo "r1_smoke_rc: $RC"
  echo "r1_smoke_log: $LOG/r1_smoke.log"
  echo "r1_info: $RUN/R1_SMOKE_INFO.txt"
} > "$RUN/PIPELINE_STATUS.txt"
note "PIPELINE DONE rc=$RC"
exit "$RC"

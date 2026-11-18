#!/bin/bash
# Post-run acceptance: R0-LHR resume result + R1 1k smoke result + current GPU state.
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
echo "=== now ==="; date '+%F %T'; uptime
echo "=== procs ==="
ps -eo pid,ppid,tty,etime,args | grep -E 'train_lhr|post_resume|run_r1_smoke|resume_r0_lhr' | grep -v grep || echo "no training process"
echo "=== gpu ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
echo "=== R0-LHR resume tail ==="
tail -25 "$LOG/resume9000.log" 2>/dev/null
echo "=== resume key lines ==="
grep -a 'PASS: 1000 iterations completed\|starting iteration\|Loading model' "$LOG/resume9000.log" 2>/dev/null | tail -5
echo "=== seed0 ==="
ls -la "$RUN/seed0/" 2>/dev/null
echo "=== RESUME_INFO ==="
cat "$RUN/RESUME_INFO.txt" 2>/dev/null
echo "=== pipeline status ==="
cat "$RUN/PIPELINE_STATUS.txt" 2>/dev/null || echo "(no PIPELINE_STATUS.txt)"
echo "=== pipeline log tail ==="
tail -20 "$LOG/post_resume.log" 2>/dev/null
echo "=== R1 smoke info ==="
cat "$RUN/R1_SMOKE_INFO.txt" 2>/dev/null || echo "(no R1_SMOKE_INFO.txt)"
echo "=== R1 smoke log tail ==="
tail -40 "$LOG/r1_smoke.log" 2>/dev/null
echo "=== R1 smoke key lines ==="
grep -a 'SymLoss enabled\|starting iteration\|PASS: 1000 iterations\|SymLoss:\|Sym error:' "$LOG/r1_smoke.log" 2>/dev/null | head -6
grep -a 'SymLoss:\|Sym error:' "$LOG/r1_smoke.log" 2>/dev/null | tail -6
echo "=== R1 run dir ==="
ls -la "$SWAP/WMP/logs/go2_lhr_example/R1/" 2>/dev/null || echo "(no R1 run dir)"
echo "=== git ==="
cd "$SWAP" && git log --oneline -3 && git status --short

#!/bin/bash
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
echo "=== now ==="; date '+%F %T'
echo "=== stop eval batch ==="
pkill -f 'run_eval_cells_only.sh' 2>/dev/null || true
pkill -f 'legged_gym/scripts/eval_lhr.py' 2>/dev/null || true
sleep 2
pgrep -af 'run_eval_cells_only|eval_lhr.py' || echo "eval stopped"
echo "=== R1 10k still running? ==="
pgrep -af 'train_lhr.py' || echo "TRAINING NOT RUNNING"
grep -a 'Learning iteration' "$RUN/logs/r1_10k.log" | tail -1
grep -a 'Mean reward:' "$RUN/logs/r1_10k.log" | tail -1
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
echo "=== why eval cell failed ==="
head -40 "$RUN/eval/R0-LHR_box_L1_LHR/run.log" 2>/dev/null | tail -25
echo "--- last lines ---"
tail -15 "$RUN/eval/R0-LHR_box_L1_LHR/run.log" 2>/dev/null

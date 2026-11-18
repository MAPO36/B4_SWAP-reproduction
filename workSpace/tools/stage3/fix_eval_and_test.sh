#!/bin/bash
# Move the ckpt backup out of the run dir, then verify one 200-trial eval cell works.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg

echo "=== move backup ckpt out of run dir ==="
mkdir -p "$RUN/backup"
if [ -f "$WMP/logs/go2_lhr_example/R0_LHR/model_9000_origin.pt" ]; then
  mv -f "$WMP/logs/go2_lhr_example/R0_LHR/model_9000_origin.pt" "$RUN/backup/model_9000_origin.pt"
  echo "moved to $RUN/backup/"
fi
ls -la "$WMP/logs/go2_lhr_example/R0_LHR/" | tail -5

echo "=== test one eval cell (200 trials, box L1 LHR) ==="
OUT=/tmp/eval_test_cell; rm -rf "$OUT"; mkdir -p "$OUT"
FAMILY=box LEVEL=1 DIRECTION=LHR TRIALS=200 TERRAIN_SEED=1 CONDITION=R0-LHR \
  LOAD_EXPERIMENT=go2_lhr_example LOAD_RUN=R0_LHR CKPT_ITER=10000 LHR_TILT_DEG=10.0 \
  OUT_DIR="$OUT" RUN_LABEL=R0-LHR_box_L1_LHR \
  python legged_gym/scripts/eval_lhr.py --task=go2_amp_lhr --headless --sim_device=cuda:0 \
  > "$OUT/run.log" 2>&1
RC=$?
echo "rc=$RC"
tail -8 "$OUT/run.log"
if [ -f "$OUT/summary.json" ]; then
  python3 - <<'PY'
import json
d = json.load(open('/tmp/eval_test_cell/summary.json'))
for k in ('run_label','condition','family','level','difficulty','eval_direction','trials_done','success','success_rate_pct','mean_ep_len','checkpoint_iter','checkpoint_sha256','vram_peak_mib','wall_time_s'):
    print(k, '=', d.get(k))
print('annotation_line =', d.get('annotation_line'))
PY
fi
echo "=== R1 training still ok ==="
grep -a 'Learning iteration' "$LOG/r1_10k.log" | tail -1
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader

#!/bin/bash
# R0-LHR resume: continue from WMP/logs/go2_lhr_example/R0_LHR/model_9000.pt for 1000 iterations
# (iter 9000 -> 10000), then copy the final ckpt + sha256 into runs/R0_LHR/seed0/ and write
# RESUME_INFO.txt documenting the interruption + resume (SWAP-lite stage 3, 2026-11-18).
#
# Usage (on the lab machine, after stopping any duplicate training):
#   nohup bash /tmp/resume_r0_lhr.sh > <RUN>/logs/resume9000_wrapper.log 2>&1 &
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
WMP=$SWAP/WMP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
mkdir -p "$LOG" "$RUN/seed0"

ts() { date '+%F %T'; }
note() { echo "[resume $(ts)] $*"; }

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$WMP" || exit 1
export PYTHONPATH=$WMP MPLBACKEND=Agg

CKPT=$WMP/logs/go2_lhr_example/R0_LHR/model_9000.pt
if [ ! -f "$CKPT" ]; then
  note "ABORT: $CKPT not found"
  exit 1
fi
note "found ckpt: $(ls -la "$CKPT")"

# no other training may run (duplicate run caused the OOM that killed the 90% run)
if pgrep -f 'train_lhr.py' >/dev/null 2>&1; then
  note "ABORT: another train_lhr.py is still running:"
  pgrep -af 'train_lhr.py'
  exit 2
fi
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
note "GPU free = ${free} MiB"
if [ "${free:-0}" -lt 15000 ]; then
  note "ABORT: need >=15000 MiB free (someone else is using the GPU)"
  exit 3
fi

note "starting resume: model_9000.pt -> 1000 more iterations (9000..10000)"
MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME=R0_LHR \
RESUME=1 LOAD_RUN=R0_LHR LOAD_CKPT=9000 START_ITER=9000 LHR_TILT_DEG=10.0 \
TERRAIN_REPORT_DIR="$RUN/terrain_check" \
python train_lhr.py --task=go2_amp_lhr --headless --num_envs=512 --sim_device=cuda:0 \
  > "$LOG/resume9000.log" 2>&1
RC=$?
note "train exit=$RC"
grep -a 'RESUME enabled\|Loading model from\|LHR gate PASS\|starting iteration' "$LOG/resume9000.log" | head -6
if [ $RC -ne 0 ]; then
  note "RESUME FAILED; tail of log:"
  tail -30 "$LOG/resume9000.log"
  exit 4
fi

FINAL=$WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt
if [ ! -f "$FINAL" ]; then
  note "ABORT: model_10000.pt missing after resume (check $LOG/resume9000.log)"
  exit 5
fi
cp -f "$FINAL" "$RUN/seed0/model_10000.pt"
sha256sum "$RUN/seed0/model_10000.pt" | cut -d' ' -f1 > "$RUN/seed0/model_10000.sha256"
SHA=$(cat "$RUN/seed0/model_10000.sha256")
cat > "$RUN/RESUME_INFO.txt" <<TXT
R0-LHR 10k final checkpoint (SWAP-lite stage 3)
original run : 2026-11-17 11:42 -> 2026-11-18 08:42, reached iteration 9000 (model_9000.pt)
interruption : 2026-11-18 ~09:52, duplicate training launch caused CUDA OOM, original process died
resume       : 2026-11-18, continued from model_9000.pt for 1000 iterations (9000 -> 10000)
final ckpt   : seed0/model_10000.pt
sha256       : ${SHA}
note         : actor-critic/optimizer/world-model states restored from the ckpt; world-model optimizer
               state is not loaded by WMPRunner.load (load_wm_optimizer=False), documented deviation.
iteration    : WMP mid-run ckpts store iter=0 (counter only advances at learn() end); the true
               iteration count was restored explicitly via START_ITER=9000.
TXT
note "DONE: $RUN/seed0/model_10000.pt sha256=$SHA"
note "RESUME_INFO: $RUN/RESUME_INFO.txt"

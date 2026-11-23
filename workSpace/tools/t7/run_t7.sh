#!/usr/bin/env bash
# T7 (R2, first module): Z2-equivariant depth encoder/decoder -- one-shot runner.
#
#   bash workSpace/tools/t7/run_t7.sh tests   # CPU/GPU unit tests (fast)
#   bash workSpace/tools/t7/run_t7.sh dump    # dump real depth frames from the LHR terrain (~2 min)
#   bash workSpace/tools/t7/run_t7.sh recon   # reconstruction comparison vanilla vs Z2 (~5 min)
#   bash workSpace/tools/t7/run_t7.sh all
#
# Logs land in workSpace/runs/T7/logs/.
set -euo pipefail

MODE="${1:-all}"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
# `gym_38.so` needs libpython3.8 from the env; the wmp env has no activate hook,
# so every script that imports isaacgym has to do this by hand (same as stage3).
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

SWAP="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TOOLS="$SWAP/workSpace/tools/t7"
RUN="$SWAP/workSpace/runs/T7"
LOG="$RUN/logs"
mkdir -p "$RUN" "$LOG"

cd "$SWAP/WMP"
export PYTHONPATH="$PWD"
STAMP="$(date +%Y%m%d-%H%M%S)"

run_tests() {
  echo "== T7 unit tests =="
  python "$TOOLS/test_z2equiv.py" 2>&1 | tee "$LOG/t7_tests_$STAMP.log"
}

run_dump() {
  echo "== T7 real depth dump (LHR terrain) =="
  OUT_DIR=../workSpace/runs/T7 STEPS="${STEPS:-60}" NUM_ENVS="${NUM_ENVS:-64}" \
    python "$TOOLS/dump_depth.py" 2>&1 | tee "$LOG/t7_dump_$STAMP.log"
}

run_recon() {
  echo "== T7 reconstruction comparison =="
  DATA="${DATA:-../workSpace/runs/T7/depth_samples.npy}" \
  OUT_DIR=../workSpace/runs/T7 STEPS="${RECON_STEPS:-800}" BATCH="${BATCH:-64}" \
    python "$TOOLS/check_recon.py" 2>&1 | tee "$LOG/t7_recon_$STAMP.log"
}

case "$MODE" in
  tests) run_tests ;;
  dump)  run_dump ;;
  recon) run_recon ;;
  all)   run_tests; run_dump; run_recon ;;
  *) echo "usage: $0 [tests|dump|recon|all]" >&2; exit 2 ;;
esac

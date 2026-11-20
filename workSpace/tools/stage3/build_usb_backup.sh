#!/bin/bash
# Build the U-disk backup for SWAP-lite stage 3/4 (T6 complete).
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
MAT=/home/ubuntu/B4_2025/Materials
R0=$SWAP/workSpace/runs/R0_LHR
R1=$SWAP/workSpace/runs/R1
T6=$SWAP/workSpace/runs/T6
USB=/media/ubuntu/__/SWAP-backup-20261120-1900
HEAD=$(git -C "$SWAP" rev-parse --short HEAD)

echo "=== now === $(date '+%F %T')  HEAD=$HEAD"
[ -d /media/ubuntu/__ ] || { echo "USB not mounted"; exit 1; }
[ -e "$USB" ] && { echo "target exists: $USB"; exit 2; }
mkdir -p "$USB"/{snapshot,wmp_overlay,materials/T6,materials/T3,runs/R0_LHR,runs/R1,runs/T6,ckpt}

echo "=== repo.bundle ==="
git -C "$SWAP" bundle create "$USB/repo.bundle" --all >/dev/null 2>&1 && echo OK

echo "=== snapshot (exclude WMP/logs, WMP/.git, runs, __pycache__) ==="
rsync -rlt --no-perms --no-owner --no-group --copy-links \
  --exclude '.git' --exclude 'WMP/.git' --exclude 'WMP/logs' \
  --exclude 'unitree_rl_gym/logs' --exclude 'workSpace/runs' \
  --exclude '__pycache__' --exclude '*.pyc' \
  "$SWAP/" "$USB/snapshot/"
echo "snapshot size: $(du -sh "$USB/snapshot" | cut -f1)"

echo "=== wmp_overlay ==="
rsync -rlt --no-perms --no-owner --no-group --copy-links "$SWAP/wmp_overlay/" "$USB/wmp_overlay/"

echo "=== materials ==="
rsync -rlt --no-perms --no-owner --no-group --copy-links "$MAT/SE/T6/" "$USB/materials/T6/"
rsync -rlt --no-perms --no-owner --no-group --copy-links "$MAT/SE/T3/" "$USB/materials/T3/"

echo "=== runs evidence ==="
for tag in R0_LHR R1; do
  src=$([ "$tag" = "R0_LHR" ] && echo "$R0" || echo "$R1")
  out="$USB/runs/$tag"
  mkdir -p "$out"
  for d in "eval_${tag,,}_summary" figures videos; do
    [ -e "$src/$d" ] && cp -a "$src/$d" "$out/" 2>/dev/null || true
  done
  for f in metrics.csv lhr_rhl_pairs.csv by_family.csv by_level.csv overall.csv checks.json manifest.json aggregate_report.md RESUME_INFO.txt R1_SMOKE_INFO.txt; do
    [ -f "$src/$f" ] && cp -f "$src/$f" "$out/" || true
  done
  [ -f "$src/seed0/model_10000.sha256" ] && cp -f "$src/seed0/model_10000.sha256" "$out/" || true
  [ -f "$src/seed0/R1_model_10000.sha256" ] && cp -f "$src/seed0/R1_model_10000.sha256" "$out/" || true
  mkdir -p "$out/logs"
  for f in resume9000.log r1_10k.log r1_smoke.log eval_r0_lhr.log eval_r1.log t6_pipeline.log; do
    [ -f "$src/logs/$f" ] && cp -f "$src/logs/$f" "$out/logs/" || true
  done
done
mkdir -p "$USB/runs/T6"
for f in compare_R0_R1.md compare_R0_R1.csv compare_R0_R1.json T6_report.md T6_README.md T6_ACCEPTANCE.md manifest_T6.json box_analysis.md T6_PIPELINE_STATUS.txt; do
  [ -f "$T6/$f" ] && cp -f "$T6/$f" "$USB/runs/T6/" || true
done
for d in figures_compare repro; do [ -e "$T6/$d" ] && cp -a "$T6/$d" "$USB/runs/T6/" || true; done
mkdir -p "$USB/runs/T6/logs"; [ -f "$T6/logs/t6_pipeline.log" ] && cp -f "$T6/logs/t6_pipeline.log" "$USB/runs/T6/logs/" || true

echo "=== ckpts (best per stage) ==="
cp -f "$SWAP/WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt" "$USB/ckpt/R0-LHR_model_10000.pt"
cp -f "$SWAP/WMP/logs/go2_lhr_example/R1/model_10000.pt" "$USB/ckpt/R1_model_10000.pt"
sha256sum "$USB/ckpt/R0-LHR_model_10000.pt" | cut -d' ' -f1 > "$USB/ckpt/R0-LHR_model_10000.sha256"
sha256sum "$USB/ckpt/R1_model_10000.pt" | cut -d' ' -f1 > "$USB/ckpt/R1_model_10000.sha256"

R0SHA=$(cat "$USB/ckpt/R0-LHR_model_10000.sha256")
R1SHA=$(cat "$USB/ckpt/R1_model_10000.sha256")
cat > "$USB/README.txt" <<EOF
SWAP-lite 阶段 3/4（T6）备份
========================================
日期      : $(date '+%F %T')
HEAD      : ${HEAD}
阶段      : T6 完成（R0-LHR 基线 + R1 SymLoss；两套 18 格 LHR/RHL 评估 + 12 视频 + Materials/SWAP-lite/T6）
执行人    : 王
项目根    : /home/ubuntu/B4_2025/SWAP
材料包    : Materials/SWAP-lite/T6（229 files, SHA256SUMS OK）

内容
----
repo.bundle            : git --all（完整提交历史）
snapshot/              : 项目快照（排除 WMP/logs、WMP/.git、unitree_rl_gym/logs、workSpace/runs、__pycache__）
wmp_overlay/           : WMP 改动 overlay（以它为准）
materials/T6, T3       : Materials/SWAP-lite/T6（229 files, 50MB）、T3（历史）
runs/R0_LHR, R1, T6    : 评估汇总/图/视频/日志/对比/box 分析（不含 eval 原始 cells，材料包中有）
ckpt/R0-LHR_model_10000.pt : R0-LHR 最终权重
     sha256 ${R0SHA}
ckpt/R1_model_10000.pt     : R1 最终权重
     sha256 ${R1SHA}

未备份
------
WMP/logs（含全部 ckpt 约 23G）、workSpace/runs 的完整 eval cells/frames；只保留汇总与视频。
如需原始 eval cells，见项目内 workSpace/runs 与 Materials/SWAP-lite/T6/eval/cells_*。

校验
----
cd 本目录 && sha256sum -c SHA256SUMS --quiet && echo OK

结果摘要（详见 runs/T6/T6_ACCEPTANCE.md）
----
- R0-LHR: LHR 72.22% / RHL 52.11% / gap 20.11 pp / 对称误差 2.33
- R1    : LHR 78.89% / RHL 58.61% / gap 20.28 pp / 对称误差 0.74（R1<R0 通过）
- 镜像 gap 整体未降低；box 的 RHL 退化已分析（L3 17.5%，已重跑复现）
EOF

echo "=== SHA256SUMS ==="
cd "$USB" || exit 1
find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
echo "files=$(find . -type f | wc -l) size=$(du -sh . | cut -f1) sha_lines=$(wc -l < SHA256SUMS)"
sha256sum -c SHA256SUMS --quiet && echo USB_SHA_OK

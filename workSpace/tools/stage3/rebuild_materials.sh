#!/bin/bash
# Rebuild Materials/SWAP-lite/T6 with final HEAD, add acceptance record, regenerate SHA256SUMS.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
R0=$SWAP/workSpace/runs/R0_LHR
R1=$SWAP/workSpace/runs/R1
T6=$SWAP/workSpace/runs/T6
TOOLS=$SWAP/workSpace/tools/stage3
MAT=/home/ubuntu/B4_2025/Materials/SWAP-lite/T6
source ~/miniconda3/etc/profile.d/conda.sh
conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH=$SWAP/WMP MPLBACKEND=Agg

rm -rf "$MAT"
python "$TOOLS/package_t6.py" --r0-dir "$R0" --r1-dir "$R1" --stage-dir "$T6" --materials "$MAT"

HEAD=$(git -C "$SWAP" rev-parse --short HEAD)
cat > "$MAT/T6_ACCEPTANCE.md" <<EOF
# T6 验收记录

- 日期：2026-11-20；执行人：王；代码 HEAD：\`${HEAD}\`
- 交付物：
  - R0-LHR 与 R1 各 **18 格** LHR/RHL 评估（200 次/格，6 项标注，对称误差）
  - **12 段 GIF 视频**（3 地形 × LHR/RHL × level 2，每条件 6 段）
  - 对比表/图：\`compare_R0_R1.md/csv/json\`、\`figures_compare/\`（成功率/gap/对称误差）
  - 材料包：README、T6_report.md、manifest.json、SHA256SUMS、eval cells/logs、scripts
  - ckpt 路径与 sha256（不复制权重）：见 \`ckpt_info.txt\`
- 指标（18 格均值）：
  - R0-LHR：LHR 72.22% / RHL 52.11% / gap 20.11 pp / 对称误差 2.33
  - R1：LHR 78.89% / RHL 58.61% / gap 20.28 pp / 对称误差 0.74
- T6 验收：
  - **对称误差 R1 < R0：通过（2.33 → 0.74，约 −68%）**
  - 镜像 gap 整体未降低（20.11 → 20.28，+0.17 pp，基本持平）；分地形结果分化：
    - stair：36.0 → 5.0 pp（明显改善）
    - gap：6.0 → 6.2 pp（持平）
    - box：18.3 → 49.7 pp（R1 的 RHL 80.2%→44.8%，退化，需后续分析）
  - 绝对成功率：R1 在两个方向均高于 R0（LHR +6.7 pp，RHL +6.5 pp）
- 说明：R1 是 SymLoss 软约束（未改网络结构），只能减小而不能保证消除镜像差异；
  box 的 RHL 退化提示固定 λ=0.05 在全地形上不均衡，T7/后续可做 λ 扫描或分地形分析。
EOF
cd "$MAT" || exit 1
find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS --quiet && echo SHA256SUMS_OK
echo "files=$(find . -type f | wc -l) size=$(du -sh . | cut -f1) sha_lines=$(wc -l < SHA256SUMS)"
ls -la
echo "=== git ==="
cd "$SWAP" && git log --oneline -2 && git status --short

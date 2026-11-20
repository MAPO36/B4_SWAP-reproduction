#!/bin/bash
# Regenerate box analysis + improved sym-error figure + T6 report/materials with the new sections.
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

echo "=== collect repro cells ==="
mkdir -p "$T6/repro/r0_box_L2_RHL" "$T6/repro/r1_box_L2_RHL"
for pair in "repro_r0_box_L2_RHL:r0_box_L2_RHL" "repro_r1_box_L2_RHL:r1_box_L2_RHL"; do
  src=/tmp/${pair%%:*}; dst=$T6/repro/${pair##*:}
  for f in summary.json trials.jsonl run.log; do [ -f "$src/$f" ] && cp -f "$src/$f" "$dst/$f"; done
done
ls -la "$T6/repro"/*/

echo "=== box analysis md ==="
python "$TOOLS/make_box_analysis.py" --r0-dir "$R0" --r1-dir "$R1" --stage-dir "$T6"
head -30 "$T6/box_analysis.md"

echo "=== improved compare figure ==="
python "$TOOLS/make_compare_figure.py" --run-dir "$T6"

echo "=== package materials ==="
python "$TOOLS/package_t6.py" --r0-dir "$R0" --r1-dir "$R1" --stage-dir "$T6" --materials "$MAT"

echo "=== update acceptance md + SHA ==="
HEAD=$(git -C "$SWAP" rev-parse --short HEAD)
cat > "$MAT/T6_ACCEPTANCE.md" <<EOF
# T6 验收记录

- 日期：2026-11-20；执行人：王；代码 HEAD：\`${HEAD}\`
- 交付物：R0-LHR / R1 各 18 格 LHR/RHL 评估（200 次/格、6 项标注、对称误差）；
  12 段 GIF；对比表/图；Materials 包（README、T6_report、manifest、SHA256SUMS、eval cells/logs、scripts）。
- 指标（18 格均值）：
  - R0-LHR：LHR 72.22% / RHL 52.11% / gap 20.11 pp / 对称误差 2.33
  - R1：LHR 78.89% / RHL 58.61% / gap 20.28 pp / 对称误差 0.74
- T6 验收：
  - **对称误差 R1 < R0：通过（2.33 → 0.74，约 −68%；box/stair/gap 与 LHR/RHL 两个方向均下降）**
  - 镜像 gap 整体未降低（20.11 → 20.28，+0.17 pp）；分地形：stair 36.0→5.0 pp（改善）、
    gap 6.0→6.2 pp（持平）、box 18.3→49.7 pp（退化，见下）
- box 退化（已复现）：R1 在 box RHL 的 L3 仅 17.5%（R0 77.5%），失败以 fail_flipped 为主
  （L3 160/200），平均存活 466 步（R0 874）；同配置重跑 L2 RHL：R1 52.0% vs 55.0%、
  R0 82.0% vs 83.0%，差异 1~3 pp，属真实退化而非噪声。局部对称误差更低但结果更差，
  说明动作对称未转化为镜像地形上的平衡能力。
- 说明：R1 是 SymLoss 软约束（未改网络结构），不能声称严格等变；box 的 RHL 退化提示固定
  λ=0.05 在依赖平台边缘落脚的地形上过强，T7 前建议做 λ 扫描或分地形加权。
- 对称误差图：\`figures/fig_compare_sym_error.png\`（9 格 × R0/R1，y 为动作空间对称误差，越低越好）；
  该图不是成功率 gap 图，成功率 gap 见 \`fig_compare_mirror_gap.png\`。
EOF
cd "$MAT" || exit 1
find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS --quiet && echo SHA256SUMS_OK
echo "files=$(find . -type f | wc -l) size=$(du -sh . | cut -f1)"
ls "$MAT/figures" | head -20

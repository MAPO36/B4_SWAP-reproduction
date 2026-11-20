#!/bin/bash
# Final repackage after adding box_analysis + repro to Materials, update STATUS/logs, commit.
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
# keep the acceptance record written earlier (package rewrites README/report only)
cp -f "$T6/T6_ACCEPTANCE.md" "$MAT/T6_ACCEPTANCE.md" 2>/dev/null || true
cd "$MAT" || exit 1
find . -type f ! -name SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort | while read -r f; do sha256sum "$f"; done > SHA256SUMS
sha256sum -c SHA256SUMS --quiet && echo SHA256SUMS_OK
echo "files=$(find . -type f | wc -l) size=$(du -sh . | cut -f1)"
echo "box md: $(ls -la T6_box_analysis.md 2>/dev/null | awk '{print $5}') bytes; repro dirs: $(ls eval/repro 2>/dev/null | wc -l)"
grep -n '3.3 对称误差\|3.4 box\|3.5 T6' T6_report.md | head
cd "$SWAP" || exit 1
python3 - <<'PY'
p = "/home/ubuntu/B4_2025/SWAP/handoff/STATUS.md"
t = open(p, encoding="utf-8").read()
note = ("- 2026-11-20 18:50 T6 报告已补充：§3.3 对称误差口径（动作空间局部一致性，h 固定不镜像）"
        "与成功率镜像 gap 的区别（box/stair/gap × LHR/RHL 分列：对称误差三个地形都降；成功率 gap 仅 stair 改善）；"
        "§3.4 box 退化分析（L3 RHL 仅 17.5%，160/200 fail_flipped；L2 RHL 重跑 52.0% vs 原 55.0%、"
        "R0 82.0% vs 83.0% → 真实可复现）；§3.5 T6 验收（对称误差通过、gap 未整体改善）。"
        "材料：`Materials/SWAP-lite/T6/T6_report.md`、`T6_box_analysis.md`、`figures/fig_compare_sym_error.png`。\n")
k = t.find("## 五、下一步")
if k != -1 and "T6 报告已补充" not in t:
    t = t[:k] + note + t[k:]
    open(p, "w", encoding="utf-8").write(t)
    print("STATUS updated")
PY
chmod 644 handoff/STATUS.md
git add -A
git -c user.name='王' -c user.email='wang@local' commit -m 'T6 报告: 对称误差口径/指标区别 + box 退化分析（重跑复现）+ 图标注; 材料包补充 box_analysis/repro（王，2026-11-20）' >/dev/null || echo "nothing to commit"
echo "HEAD=$(git rev-parse --short HEAD)"
git log --oneline -2
git status --short

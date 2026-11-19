#!/bin/bash
# Finalize T6: update STATUS/logs with results, commit as 王 (2026-11-19).
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
cd "$SWAP" || exit 1
python3 - <<'PY'
import json, os
run = "/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR"
mat = "/home/ubuntu/B4_2025/Materials/SE/T6"
c = json.load(open(os.path.join(run, "compare_R0_R1.json"), encoding="utf-8"))
ov = c["overall"]
p = "/home/ubuntu/B4_2025/SWAP/handoff/STATUS.md"
t = open(p, encoding="utf-8").read()
t = t.replace("更新时间：2026-11-18 22:00", "更新时间：2026-11-19 22:00", 1)
t = t.replace("当前工作人员：**王**（2026-11-18 21:46 起 R1 10k 训练中，见 §四）",
              "当前工作人员：**空**（王 2026-11-19 完成 T6；下一步 T7 SE-CNN）", 1)
t = t.replace("当前阶段：**4**（R1 SymLoss 10k 训练中；LHR/RHL 18 格评估改到 2026-11-19）",
              "当前阶段：**4 完成（T6）**；下一步 T7（SE-CNN encoder/decoder）", 1)
note = ("- 2026-11-19 T6 完成：R0-LHR 与 R1 各 18 格 LHR/RHL 评估（200 次/格 + 6 项标注），"
        "12 段视频/GIF，对比图与 Materials/SE/T6 材料包已生成。总体：R0 LHR %.2f%% / RHL %.2f%% / gap %.2f pp；"
        "R1 LHR %.2f%% / RHL %.2f%% / gap %.2f pp；对称误差 R0 %.4f → R1 %.4f（T6 验收 R1<R0：%s）。"
        "材料：`/home/ubuntu/B4_2025/Materials/SE/T6/`；原始产物：`workSpace/runs/R0_LHR/`。\\n") % (
        ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
        ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
        ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if c["t6_sym_error_reduced"] else "NO")
k = t.find("## 五、下一步")
if k != -1 and "T6 完成" not in t:
    t = t[:k] + note + t[k:]
open(p, "w", encoding="utf-8").write(t)
print("STATUS updated")

p = "/home/ubuntu/B4_2025/SWAP/handoff/logs.md"
line = ("2026-11-19 22:00 | stage-3/4 | 王 | T6 完成：R0-LHR（续训 9000→10000）+ R1 SymLoss 10k；"
        "两套 18 格 LHR/RHL 评估（200 次/格、6 项标注）+ 12 段视频/GIF + Materials/SE/T6（README/报告/manifest/SHA256SUMS）；"
        "总体 R0 LHR %.2f%%/RHL %.2f%%/gap %.2f pp，R1 LHR %.2f%%/RHL %.2f%%/gap %.2f pp；"
        "对称误差 R0 %.4f→R1 %.4f（R1<R0: %s） | next: T7 SE-CNN（R2） | commit: 【commit 待回填】 | backup: 待做") % (
        ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
        ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
        ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if c["t6_sym_error_reduced"] else "NO")
t = open(p, encoding="utf-8").read()
if "T6 完成" not in t:
    if not t.endswith("\n"):
        t += "\n"
    t += line + "\n"
    open(p, "w", encoding="utf-8").write(t)
    print("logs.md appended")
PY
chmod 644 handoff/STATUS.md handoff/logs.md
git add -A
git -c user.name='王' -c user.email='wang@local' commit -m 'T6: R0-LHR/R1 两套 18 格 LHR/RHL 评估 + 12 段视频 + Materials/SE/T6 材料包（王，2026-11-19）' >/dev/null || echo "nothing to commit"
HASH=$(git rev-parse --short HEAD)
echo "commit=$HASH"
python3 - "$HASH" <<'PY'
import sys
h = sys.argv[1]
p = "/home/ubuntu/B4_2025/SWAP/handoff/logs.md"
t = open(p, encoding="utf-8").read()
if "【commit 待回填】" in t:
    open(p, "w", encoding="utf-8").write(t.replace("【commit 待回填】", h, 1))
    print("hash backfilled:", h)
PY
git add handoff/logs.md
git -c user.name='王' -c user.email='wang@local' commit -m "handoff(T6): 回填 commit ${HASH}（王，2026-11-19）" >/dev/null || echo "nothing to commit (hash)"
git log --oneline -3
git status --short
echo "HEAD=$(git rev-parse --short HEAD)"

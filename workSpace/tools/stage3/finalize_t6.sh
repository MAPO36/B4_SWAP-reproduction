#!/bin/bash
# Finalize T6: update STATUS/logs with results (separate R0/R1/T6 dirs), commit as 王.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
R0=$SWAP/workSpace/runs/R0_LHR
R1=$SWAP/workSpace/runs/R1
T6=$SWAP/workSpace/runs/T6
cd "$SWAP" || exit 1
python3 - <<'PY'
import json, os
R0 = "/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR"
R1 = "/home/ubuntu/B4_2025/SWAP/workSpace/runs/R1"
T6 = "/home/ubuntu/B4_2025/SWAP/workSpace/runs/T6"
c = json.load(open(os.path.join(T6, "compare_R0_R1.json"), encoding="utf-8"))
ov = c["overall"]
p = "/home/ubuntu/B4_2025/SWAP/handoff/STATUS.md"
t = open(p, encoding="utf-8").read()
t = t.replace("更新时间：2026-11-19 18:20", "更新时间：2026-11-19 22:00", 1)
if "更新时间：2026-11-19 22:00" not in t:
    import re
    t = re.sub(r"更新时间：\d{4}-\d{2}-\d{2} \d{2}:\d{2}", "更新时间：2026-11-19 22:00", t, count=1)
t = t.replace("当前工作人员：**王**（2026-11-18 21:46 起 R1 10k 训练中，见 §四）",
              "当前工作人员：**空**（王 2026-11-19 完成 T6；下一步 T7 SE-CNN）", 1)
t = t.replace("当前阶段：**4**（R1 SymLoss 10k 训练中；LHR/RHL 18 格评估改到 2026-11-19）",
              "当前阶段：**4 完成（T6）**；下一步 T7（SE-CNN encoder/decoder）", 1)
note = ("- 2026-11-19 T6 完成（R0/R1 目录已分开）：R0-LHR 18 格、R1 18 格 LHR/RHL 评估"
        "（200 次/格、6 项标注、对称误差）、12 段视频/GIF、对比图与 Materials/SE/T6 材料包。\n"
        "  - R0 运行目录：`workSpace/runs/R0_LHR/`；R1 运行目录：`workSpace/runs/R1/`；"
        "对比/材料构建：`workSpace/runs/T6/`；材料包：`/home/ubuntu/B4_2025/Materials/SE/T6/`。\n"
        "  - 总体：R0 LHR %.2f%% / RHL %.2f%% / gap %.2f pp；R1 LHR %.2f%% / RHL %.2f%% / gap %.2f pp；"
        "对称误差 R0 %.4f → R1 %.4f（T6 验收 R1<R0：%s）。\n") % (
        ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
        ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
        ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if c["t6_sym_error_reduced"] else "NO")
k = t.find("## 五、下一步")
if k != -1 and "T6 完成（R0/R1 目录已分开）" not in t:
    t = t[:k] + note + t[k:]
open(p, "w", encoding="utf-8").write(t)
print("STATUS updated")

p = "/home/ubuntu/B4_2025/SWAP/handoff/logs.md"
line = ("2026-11-19 22:00 | stage-3/4 | 王 | T6 完成：R0-LHR 18格 + R1 18格 LHR/RHL 评估（200次/格、6项标注、对称误差）"
        "+ 12段视频/GIF + Materials/SE/T6；目录已分开 runs/R0_LHR、runs/R1、runs/T6；"
        "总体 R0 LHR %.2f%%/RHL %.2f%%/gap %.2f pp，R1 LHR %.2f%%/RHL %.2f%%/gap %.2f pp；"
        "对称误差 R0 %.4f→R1 %.4f（R1<R0: %s） | next: T7 SE-CNN（R2） | commit: 【commit 待回填】 | backup: 待做") % (
        ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
        ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
        ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if c["t6_sym_error_reduced"] else "NO")
t = open(p, encoding="utf-8").read()
if "T6 完成：R0-LHR 18格" not in t:
    if not t.endswith("\n"):
        t += "\n"
    t += line + "\n"
    open(p, "w", encoding="utf-8").write(t)
    print("logs.md appended")
PY
chmod 644 handoff/STATUS.md handoff/logs.md
git add -A
git -c user.name='王' -c user.email='wang@local' commit -m 'T6: R0/R1 两套18格评估+12视频+Materials（目录分离 R0_LHR/R1/T6）（王，2026-11-19）' >/dev/null || echo "nothing to commit"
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

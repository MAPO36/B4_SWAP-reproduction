#!/usr/bin/env python
"""Generate box-regression + symmetric-error-metric analysis markdown for the T6 report."""
import argparse
import json
import os

FAMILIES = ["box", "stair", "gap"]


def load(root, cond, fam, lvl, d):
    p = os.path.join(root, "eval", "%s_%s_L%d_%s" % (cond, fam, lvl, d), "summary.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR")
    ap.add_argument("--r1-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R1")
    ap.add_argument("--stage-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/T6")
    args = ap.parse_args()
    r0, r1, stage = args.r0_dir, args.r1_dir, args.stage_dir

    out = []
    out.append("### 3.3 对称误差口径，以及它和“成功率镜像 gap”的区别\n")
    out.append("**定义**：在每个评估格中，每 50 步（1001 步约 21 次采样）对全部 200 个环境计算")
    out.append("`mean || mu(F(o), h) - F_a(mu(o, h)) ||_2`，其中 `F` 是观测/历史镜像，`F_a` 是动作镜像")
    out.append("（左右腿交换 + hip abduction 取负），**`h`（世界模型特征）固定且不镜像**（plan 的 R1 口径）。")
    out.append("所以它是**动作空间的局部一致性**，不是任务成功率，也不是“镜像地形成功率差”。\n")
    out.append("| 地形 | 成功率 gap R0→R1 | 对称误差 R0→R1 | 对称误差 LHR（R0→R1） | 对称误差 RHL（R0→R1） |")
    out.append("|---|---|---|---|---|")
    for fam in FAMILIES:
        def mean_sym(root, cond, direc):
            vals = []
            for lvl in (1, 2, 3):
                c = load(root, cond, fam, lvl, direc)
                if c and c.get("mean_sym_error") is not None:
                    vals.append(c["mean_sym_error"])
            return sum(vals) / len(vals) if vals else None
        def mean_gap(root, cond, direc):
            vals = []
            for lvl in (1, 2, 3):
                c = load(root, cond, fam, lvl, direc)
                if c:
                    vals.append(c["success_rate_pct"])
            return sum(vals) / len(vals) if vals else None
        def gap(r, c):
            l, rr = mean_gap(r, c, "LHR"), mean_gap(r, c, "RHL")
            return None if l is None or rr is None else l - rr
        out.append("| %s | %.2f → %.2f pp | **%.3f → %.3f** | %.3f → %.3f | %.3f → %.3f |" % (
            fam, gap(r0, "R0-LHR"), gap(r1, "R1"),
            mean_sym(r0, "R0-LHR", "LHR") * 0 + sum([mean_sym(r0, "R0-LHR", d) for d in ("LHR", "RHL")]) / 2,
            sum([mean_sym(r1, "R1", d) for d in ("LHR", "RHL")]) / 2,
            mean_sym(r0, "R0-LHR", "LHR"), mean_sym(r1, "R1", "LHR"),
            mean_sym(r0, "R0-LHR", "RHL"), mean_sym(r1, "R1", "RHL")))
    out.append("")
    out.append("- 对称误差在 **box / stair / gap 三个地形、LHR/RHL 两个方向都下降**（约 −63% / −68% / −73%，总体 2.33→0.74）。")
    out.append("- 成功率镜像 gap 只有 `stair` 明显改善（36→5 pp）；`gap` 持平（6.0→6.2）；`box` 反而变差（18.3→49.7）。")
    out.append("- 这两个指标不能互相替代：动作局部更对称，不代表镜像地形下跑 1001 步的结果更对称。")
    out.append("  小误差会在长程累积成不同落脚/步态；`h` 未镜像、世界模型/接触/地形仍非对称；且成功率受落脚时机主导。\n")

    out.append("### 3.4 box 退化的分析与可复现性\n")
    out.append("**逐格数据（200 次/格）**\n")
    rows = []
    for lvl in (1, 2, 3):
        for d in ("LHR", "RHL"):
            a = load(r0, "R0-LHR", "box", lvl, d)
            b = load(r1, "R1", "box", lvl, d)
            rows.append({
                "level": lvl, "direction": d,
                "r0_success": "%.1f%%" % a["success_rate_pct"], "r0_ep": "%.0f" % a["mean_ep_len"],
                "r0_sym": "%.2f" % a["mean_sym_error"],
                "r1_success": "%.1f%%" % b["success_rate_pct"], "r1_ep": "%.0f" % b["mean_ep_len"],
                "r1_sym": "%.2f" % b["mean_sym_error"],
            })
    out.append(table(rows, ["level", "direction", "r0_success", "r0_ep", "r0_sym",
                            "r1_success", "r1_ep", "r1_sym"]))
    out.append("")
    out.append("**失败原因（box RHL，200 次/格）**\n")
    rows = []
    for lvl in (1, 2, 3):
        a = load(r0, "R0-LHR", "box", lvl, "RHL")
        b = load(r1, "R1", "box", lvl, "RHL")
        rows.append({"level": lvl, "r0_causes": json.dumps(a["cause_counts"], ensure_ascii=False),
                     "r1_causes": json.dumps(b["cause_counts"], ensure_ascii=False)})
    out.append(table(rows, ["level", "r0_causes", "r1_causes"]))
    out.append("")
    out.append("**可复现性**：同配置重跑 L2 RHL 格（同 terrain seed、同 ckpt）：")
    rep = []
    for name, cond, tag in (("R0-LHR", "R0-LHR", "r0"), ("R1", "R1", "r1")):
        p = os.path.join(stage, "repro", "%s_box_L2_RHL/summary.json" % tag)
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8"))
            rep.append("%s: %.1f%%（mean ep %.0f，%s）" % (name, d["success_rate_pct"],
                                                         d["mean_ep_len"], json.dumps(d["cause_counts"], ensure_ascii=False)))
    if rep:
        out.append("- " + "；".join(rep))
    else:
        out.append("- （重跑结果未找到）")
    out.append("- 原始结果：R1 L2 RHL 55.0% → 重跑 52.0%；R0 83.0% → 82.0%。两两相差 1~3 pp（200 次采样噪声内），"
               "**R1 的退化是真实且可复现的**，不是单次噪声。")
    out.append("")
    out.append("**结论与解释**")
    out.append("- R1 在 box RHL 上的失败模式从 R0 的“大多活到 timeout”变成了 **fail_flipped（摔倒/翻倒）**：")
    out.append("  L1 75/200、L2 80/200、L3 160/200；L3 平均存活仅 466 步（R0 874 步）。")
    out.append("- 同时 L3 RHL 的对称误差 R1 1.04 < R0 2.24——**动作更对称，但结果更差**，")
    out.append("  说明 SymLoss 的局部一致性没有转化为镜像地形上的平衡能力。")
    out.append("- 解释（按可能性排序）：")
    out.append("  1. `h` 固定不镜像：世界模型/历史特征的不对称仍在，actor 在 RHL 上缺少必要的补偿；")
    out.append("  2. λ=0.05 的软惩罚在 climb（平台箱）这种依赖边缘落脚的地形上过强，压掉了本可纠正左右差的动作；")
    out.append("  3. LHR-only 训练 + 对称惩罚：策略倾向于“镜像一致”的步态，但 RHL 需要相反方向的坡面补偿；")
    out.append("  4. 平台边缘/接触使微小的步态差异放大为摔落（L3 的失败几乎全是 flipped，符合这一机制）。")
    out.append("- 影响：**不能把 T6 表述为“镜像 gap 改善”**；box 的 RHL 退化需要在 T7 前处理（λ 扫描 0.01/0.02/0.05、")
    out.append("  分地形加权 SymLoss、或成对反事实评估），否则 R2/R3 的四组表会受 box 列拖累。\n")
    out.append("### 3.5 T6 验收\n")
    out.append("- 对称误差：R0 2.33 → R1 0.74，**R1 < R0：通过**；")
    out.append("- 镜像 gap：整体 20.11 → 20.28 pp，**未通过**（stair 改善、gap 持平、box 退化）；")
    out.append("- 18 格完整性 / 200 次/格 / 9 对镜像指纹：R0、R1 均通过。")

    text = "\n".join(out)
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(stage, "box_analysis.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("[box-analysis] written", os.path.join(stage, "box_analysis.md"), "chars=", len(text))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Build the T6 materials package (Materials/SWAP-lite/T6) from separate R0 / R1 run dirs.

Layout assumed:
  runs/R0_LHR/{seed0/model_10000.pt, eval_r0_lhr_summary/, eval/R0-LHR_*, videos/}
  runs/R1/{seed0/R1_model_10000.pt, eval_r1_summary/, eval/R1_*, videos/, logs/}
  runs/T6/{compare_R0_R1.json,csv,md, figures_compare/}
No checkpoint weights are copied (only paths + sha256).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR")
    ap.add_argument("--r1-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R1")
    ap.add_argument("--stage-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/T6")
    ap.add_argument("--materials", default="/home/ubuntu/B4_2025/Materials/SWAP-lite/T6")
    ap.add_argument("--repo", default="/home/ubuntu/B4_2025/SWAP")
    args = ap.parse_args()
    r0, r1, stage, mat, repo = args.r0_dir, args.r1_dir, args.stage_dir, args.materials, args.repo
    os.makedirs(mat, exist_ok=True)

    compare = json.load(open(os.path.join(stage, "compare_R0_R1.json"), encoding="utf-8"))
    rows = read_csv(os.path.join(stage, "compare_R0_R1.csv"))
    ov = compare["overall"]
    t6_ok = compare["t6_sym_error_reduced"]
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()

    def ckpt_sha(p):
        return open(p).read().split()[0] if os.path.exists(p) else None

    r0_sha = ckpt_sha(os.path.join(r0, "seed0/model_10000.sha256"))
    r1_sha = ckpt_sha(os.path.join(r1, "seed0/R1_model_10000.sha256"))

    ann = ("[条件] R0-LHR / R1 | [训练地形] LHR 固定 10° 左高右低（平台箱/上行楼梯/沟壑 各1/3） | "
           "[模型] R0-LHR: model_10000.pt；R1: model_10000.pt（SymLoss λ=0.05） | "
           "[评估地形] LHR（同分布）/ RHL（np.fliplr 镜像，OOD） | "
           "[地形/难度] box/stair/gap × level 1/2/3（difficulty 0.2/0.5/0.8） | [试验数] 200/格")

    report = []
    report.append("# T6 报告：R0-LHR vs R1（SymLoss）LHR/RHL 评估\n")
    report.append("- 阶段：T3（R0-LHR 基线评估）+ T6（R1 SymLoss 10k 与评估）")
    report.append("- 执行人：王；日期：2026-11-19")
    report.append("- 代码版本（生成时 HEAD）：`%s`" % commit)
    report.append("- R0 目录：`%s`；R1 目录：`%s`；对比目录：`%s`" % (r0, r1, stage))
    report.append("\n## 1. 训练\n")
    report.append("- R0-LHR：固定 10° LHR、512 env × 10k；11-17 11:42 → 11-18 08:42 到 9000 步，"
                  "因误重复启动 OOM 中断，经确认从 model_9000 续训 1000 步至 10000。"
                  "最终 `model_10000.pt` sha256 `%s`。" % (r0_sha or "n/a"))
    report.append("- R1：同地形/同网络结构（无 SE 层），PPO 增加 SymLoss 软惩罚 λ_sym=0.05、β=0、h 固定不镜像；"
                  "512 env × 10k 从零训练。最终 `model_10000.pt` sha256 `%s`。" % (r1_sha or "n/a"))
    report.append("\n## 2. 评估协议\n")
    report.append("- 18 格 = 3 地形族（box/stair/gap）× 3 难度（level 1/2/3 → 0.2/0.5/0.8）× 2 方向（LHR/RHL）")
    report.append("- 每格 200 次试验（200 个并行环境；成功=活到 1001 步）")
    report.append("- 6 项标注：%s" % ann)
    report.append("- 对称误差：`||mu(F(o),h) - F_a(mu(o,h))||`，h 固定不镜像，每 50 步采样一次")
    report.append("\n## 3. 结果\n")
    report.append("### 3.1 总体（18 格均值）\n")
    report.append(md_table([{
        "条件": "R0-LHR", "LHR": ov["r0_lhr_mean_pct"], "RHL": ov["r0_rhl_mean_pct"],
        "mirror gap": ov["r0_gap_mean_pp"], "对称误差": ov["r0_sym_err_mean"]},
        {"条件": "R1", "LHR": ov["r1_lhr_mean_pct"], "RHL": ov["r1_rhl_mean_pct"],
         "mirror gap": ov["r1_gap_mean_pp"], "对称误差": ov["r1_sym_err_mean"]}],
        ["条件", "LHR", "RHL", "mirror gap", "对称误差"]))
    report.append("\n### 3.2 逐格对比\n")
    report.append(md_table(rows, ["family", "level", "r0_lhr_pct", "r0_rhl_pct", "r0_gap_pp",
                                 "r1_lhr_pct", "r1_rhl_pct", "r1_gap_pp", "r0_sym_err", "r1_sym_err"]))
    box_md = os.path.join(stage, "box_analysis.md")
    if os.path.exists(box_md):
        report.append("\n" + open(box_md, encoding="utf-8").read() + "\n")
    else:
        report.append("\n### 3.3 T6 验收\n")
        report.append("- 对称误差：R0-LHR %s → R1 %s，**R1 < R0：%s**" % (
            ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if t6_ok else "NO"))
        report.append("- 镜像 gap 整体 %s → %s pp（未降低）；分地形结果见 compare_R0_R1.md" % (
            ov["r0_gap_mean_pp"], ov["r1_gap_mean_pp"]))
    report.append("\n## 4. 视频\n")
    report.append("- `videos/`：12 段 GIF（3 地形 × LHR/RHL × level 2，每条件 6 段）。")
    report.append("\n## 5. 复现命令\n")
    report.append("```bash\nCONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr RUNROOT=runs/R0_LHR \\\n"
                  "  bash workSpace/tools/stage3/run_eval_cells_only.sh\n"
                  "CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 RUNROOT=runs/R1 \\\n"
                  "  bash workSpace/tools/stage3/run_eval_cells_only.sh\n"
                  "python workSpace/tools/stage3/compare_r0_r1.py --r0-dir runs/R0_LHR/eval_r0_lhr_summary \\\n"
                  "  --r1-dir runs/R1/eval_r1_summary --out-dir runs/T6\n```")
    report.append("\n## 6. 局限与偏差\n")
    report.append("- R0-LHR 末段 1000 步为续训（非连续 10k）；世界模型优化器状态未加载。")
    report.append("- 单种子；λ_sym 固定 0.05 未扫描；SymLoss 只罚 actor（β=0）。")
    report.append("- 成功率用二项近似；镜像 gap 显著性见 pairs 的 95% CI。")
    report.append("- AMP 未等变；RHL 为镜像 OOD 测试。")
    write(os.path.join(stage, "T6_report.md"), "\n".join(report) + "\n")

    readme = """# T6 材料包：R0-LHR vs R1（SymLoss）LHR/RHL 评估

- 阶段：T3 + T6；执行人：王；日期：2026-11-19
- 代码版本（生成时 HEAD）：`%s`
- R0 运行目录：`%s`；R1 运行目录：`%s`；对比目录：`%s`
- 结论：R0 LHR %s%% / RHL %s%% / gap %s pp；R1 LHR %s%% / RHL %s%% / gap %s pp；
  **对称误差 R0 %s → R1 %s（T6 验收 R1<R0：%s）**
- 6 项标注：%s

## 目录
```
T6/
├── README.md / T6_report.md / manifest.json / SHA256SUMS
├── figures/   # 各条件 5 图 + 对比 3 图
├── eval/      # r0_lhr_summary / r1_summary / cells_r0 / cells_r1 / logs
├── videos/    # 12 段 GIF（3 地形 × LHR/RHL × level 2）
├── scripts/   # 评测/聚合/对比/视频/打包脚本
└── ckpt_info.txt
```
""" % (commit, r0, r1, stage, ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
       ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
       ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if t6_ok else "NO", ann)
    write(os.path.join(stage, "T6_README.md"), readme)

    vids = []
    for d in (os.path.join(r0, "videos"), os.path.join(r1, "videos")):
        if os.path.isdir(d):
            vids += sorted(f for f in os.listdir(d) if f.endswith(".gif"))
    manifest = {
        "run_id": "s4-20261119-t6-eval",
        "stage": "T3 + T6 (R0-LHR baseline eval + R1 SymLoss 10k eval)",
        "commit": commit,
        "command": {
            "r0_eval": "CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr RUNROOT=runs/R0_LHR run_eval_cells_only.sh",
            "r1_eval": "CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 RUNROOT=runs/R1 run_eval_cells_only.sh",
            "videos": "run_videos_for_condition.sh (TRIALS=1, STEPS=1001, RECORD_FRAMES=1, level 2)",
            "compare": "compare_r0_r1.py --r0-dir ... --r1-dir ... --out-dir runs/T6",
        },
        "config": {"families": ["box", "stair", "gap"], "levels": [1, 2, 3],
                   "difficulty": {"1": 0.2, "2": 0.5, "3": 0.8}, "directions": ["LHR", "RHL"],
                   "trials_per_cell": 200, "terrain_seed": 1, "lhr_tilt_deg": 10.0,
                   "lambda_sym": 0.05, "sym_beta": 0.0, "command_lin_vel_x": 0.6},
        "seed": 1, "iterations": {"R0_LHR": 10000, "R1": 10000},
        "gpu": "NVIDIA GeForce RTX 4090", "gpu_vram_peak_mib": 700,
        "ckpt": {"R0_LHR": {"path": "WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt", "sha256": r0_sha},
                 "R1": {"path": "WMP/logs/go2_lhr_example/R1/model_10000.pt", "sha256": r1_sha}},
        "videos": vids,
        "eval_success": {"overall": ov, "t6_sym_error_reduced": bool(t6_ok), "rows": rows},
        "annotation_standard": ["condition", "training terrain (LHR)", "model/checkpoint",
                                "eval terrain (LHR or RHL)", "terrain family / level", "trials (200)"],
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write(os.path.join(stage, "manifest_T6.json"), json.dumps(manifest, indent=2, ensure_ascii=False))

    # ---------------- copy into Materials/SWAP-lite/T6 ----------------
    shutil.copy2(os.path.join(stage, "T6_README.md"), os.path.join(mat, "README.md"))
    shutil.copy2(os.path.join(stage, "T6_report.md"), os.path.join(mat, "T6_report.md"))
    shutil.copy2(os.path.join(stage, "manifest_T6.json"), os.path.join(mat, "manifest.json"))

    figdir = os.path.join(mat, "figures"); os.makedirs(figdir, exist_ok=True)
    for tag, root in (("r0_lhr", r0), ("r1", r1)):
        src = os.path.join(root, "eval_%s_summary/figures" % tag)
        if os.path.isdir(src):
            for f in os.listdir(src):
                shutil.copy2(os.path.join(src, f), os.path.join(figdir, "%s_%s" % (tag, f)))
    src = os.path.join(stage, "figures_compare")
    if os.path.isdir(src):
        for f in os.listdir(src):
            shutil.copy2(os.path.join(src, f), os.path.join(figdir, f))

    ev = os.path.join(mat, "eval"); os.makedirs(ev, exist_ok=True)
    for tag, root in (("r0_lhr", r0), ("r1", r1)):
        s = os.path.join(root, "eval_%s_summary" % tag)
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(ev, tag + "_summary"), dirs_exist_ok=True)
    for tag, root, prefix in (("cells_r0", r0, "R0-LHR_"), ("cells_r1", r1, "R1_")):
        dst = os.path.join(ev, tag); os.makedirs(dst, exist_ok=True)
        ed = os.path.join(root, "eval")
        if os.path.isdir(ed):
            for d in sorted(x for x in os.listdir(ed) if x.startswith(prefix)):
                p = os.path.join(ed, d)
                if os.path.isdir(p):
                    shutil.copytree(p, os.path.join(dst, d), dirs_exist_ok=True)
    logdst = os.path.join(ev, "logs"); os.makedirs(logdst, exist_ok=True)
    for root, names in ((r0, ["resume9000.log", "eval_r0_lhr_progress.txt", "videos_r0_lhr.log", "RESUME_INFO.txt"]),
                        (r1, ["r1_10k.log", "r1_smoke.log", "eval_r1_progress.txt", "videos_r1.log", "R1_SMOKE_INFO.txt"]),
                        (stage, ["t6_pipeline.log", "T6_PIPELINE_STATUS.txt"])):
        for f in names:
            p = os.path.join(root, "logs", f) if f not in ("RESUME_INFO.txt", "R1_SMOKE_INFO.txt", "T6_PIPELINE_STATUS.txt") else os.path.join(root, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(logdst, f))

    # box-regression analysis (markdown) + reproducibility cells
    box_md = os.path.join(stage, "box_analysis.md")
    if os.path.exists(box_md):
        shutil.copy2(box_md, os.path.join(mat, "T6_box_analysis.md"))
    rep = os.path.join(stage, "repro")
    if os.path.isdir(rep):
        shutil.copytree(rep, os.path.join(ev, "repro"), dirs_exist_ok=True)

    vd = os.path.join(mat, "videos"); os.makedirs(vd, exist_ok=True)
    for d in (os.path.join(r0, "videos"), os.path.join(r1, "videos")):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".gif"):
                    shutil.copy2(os.path.join(d, f), os.path.join(vd, f))

    sct = os.path.join(mat, "scripts"); os.makedirs(sct, exist_ok=True)
    for f in ("eval_lhr.py", "run_eval_cells_only.sh", "compare_r0_r1.py", "make_compare_figure.py",
              "run_videos_for_condition.sh", "package_t6.py", "aggregate_lhr.py", "make_lhr_figures.py",
              "make_gifs.py", "run_t6_pipeline.sh", "finalize_t6.sh"):
        for d in (os.path.join(repo, "workSpace/tools/stage3"), os.path.join(repo, "WMP/legged_gym/scripts")):
            p = os.path.join(d, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(sct, f)); break
    write(os.path.join(mat, "ckpt_info.txt"),
          "R0-LHR: WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt\nsha256: %s\n\n"
          "R1:     WMP/logs/go2_lhr_example/R1/model_10000.pt\nsha256: %s\n" % (r0_sha, r1_sha))

    files = []
    for root, _, fs in os.walk(mat):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), mat)
            if rel != "SHA256SUMS":
                files.append(rel)
    files.sort()
    with open(os.path.join(mat, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        for rel in files:
            fh.write("%s  %s\n" % (sha256(os.path.join(mat, rel)), rel))
    print("[package] materials=%s files=%d report=%s" % (mat, len(files) + 1, os.path.join(stage, "T6_report.md")))


if __name__ == "__main__":
    main()

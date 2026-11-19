#!/usr/bin/env python
"""Build the T6 materials package: Materials/SE/T6 (README, report, manifest, figures,
eval cells, 12 GIF videos, logs, scripts, SHA256SUMS). No checkpoints are copied."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess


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
    ap.add_argument("--run-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR")
    ap.add_argument("--materials", default="/home/ubuntu/B4_2025/Materials/SE/T6")
    ap.add_argument("--repo", default="/home/ubuntu/B4_2025/SWAP")
    args = ap.parse_args()
    run, mat, repo = args.run_dir, args.materials, args.repo
    os.makedirs(mat, exist_ok=True)

    compare = json.load(open(os.path.join(run, "compare_R0_R1.json"), encoding="utf-8"))
    rows = read_csv(os.path.join(run, "compare_R0_R1.csv"))
    ov = compare["overall"]
    t6_ok = compare["t6_sym_error_reduced"]
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--short", "HEAD"], text=True).strip()

    r0_sha = None
    p = os.path.join(run, "seed0/model_10000.sha256")
    if os.path.exists(p):
        r0_sha = open(p).read().split()[0]
    r1_sha = None
    p = os.path.join(run, "seed0/R1_model_10000.sha256")
    if os.path.exists(p):
        r1_sha = open(p).read().split()[0]

    ann = ("[条件] R0-LHR / R1 | [训练地形] LHR 固定 10° 左高右低（平台箱/上行楼梯/沟壑 各1/3） | "
           "[模型] R0-LHR: model_10000.pt；R1: model_10000.pt（SymLoss λ=0.05） | "
           "[评估地形] LHR（同分布）/ RHL（np.fliplr 镜像，OOD） | "
           "[地形/难度] box/stair/gap × level 1/2/3（difficulty 0.2/0.5/0.8） | [试验数] 200/格")

    report = []
    report.append("# T6 报告：R0-LHR vs R1（SymLoss）LHR/RHL 评估\n")
    report.append("- 阶段：T3（R0-LHR 基线评估）+ T6（R1 SymLoss 10k 与评估）")
    report.append("- 执行人：王；日期：2026-11-19")
    report.append("- 代码版本（生成时 HEAD）：`%s`" % commit)
    report.append("- 运行目录：`%s`" % run)
    report.append("\n## 1. 训练\n")
    report.append("- R0-LHR：固定 10° LHR 地形、512 env × 10k；11-17 11:42 → 11-18 08:42 到 9000 步，"
                  "因误重复启动 OOM 中断，经用户确认从 model_9000 续训 1000 步至 10000（记录见 RESUME_INFO.txt）。"
                  "最终 `model_10000.pt` sha256 `%s`。" % (r0_sha or "n/a"))
    report.append("- R1：同地形/同网络结构（无 SE 层），PPO 增加 SymLoss 软惩罚 λ_sym=0.05、β=0、h 固定不镜像；"
                  "512 env × 10k 从零训练，最终 `model_10000.pt` sha256 `%s`。" % (r1_sha or "n/a"))
    report.append("\n## 2. 评估协议\n")
    report.append("- 18 格 = 3 地形族（box/stair/gap）× 3 难度（level 1/2/3 → difficulty 0.2/0.5/0.8）× 2 方向（LHR/RHL）")
    report.append("- 每格 200 次试验（200 个并行环境、每环境统计第一次 episode，成功=活到 1001 步）")
    report.append("- 6 项标注：%s" % ann)
    report.append("- 地形指纹逐格记录；LHR/RHL 为逐像素镜像（`np.fliplr`），配对校验 9/9。")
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
    report.append("\n### 3.3 T6 验收\n")
    report.append("- 对称误差：R0-LHR %s → R1 %s，**R1 < R0：%s**（h 固定、不镜像）" % (
        ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if t6_ok else "NO"))
    report.append("- 18 格完整性/试验数/镜像配对校验：R0=%s，R1=%s（cells %d/%d）" % (
        ov["r0_checks_pass"], ov["r1_checks_pass"], ov["r0_cells"], ov["r1_cells"]))
    report.append("- 注：R1 是软约束（不改网络结构），不能声称严格等变；报告同时给出对称误差与成功率。")
    report.append("\n## 4. 视频\n")
    report.append("- `videos/`：12 段 GIF（3 地形 × LHR/RHL × level 2），来自 eval_lhr.py 的 viewer 帧录制。")
    report.append("\n## 5. 复现命令\n")
    report.append("```bash\n# 18 格评估（每条件）\nCONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr MEASURE_SYM=1 \\\n"
                  "  bash workSpace/tools/stage3/run_eval_cells_only.sh\n"
                  "CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 MEASURE_SYM=1 \\\n"
                  "  bash workSpace/tools/stage3/run_eval_cells_only.sh\n"
                  "python workSpace/tools/stage3/compare_r0_r1.py --run-dir workSpace/runs/R0_LHR\n```")
    report.append("\n## 6. 局限与偏差\n")
    report.append("- R0-LHR 末段 1000 步为续训（非连续 10k）；世界模型优化器状态未加载（WMPRunner 默认）。")
    report.append("- 单种子；λ_sym 固定 0.05 未做扫描；R1 的 SymLoss 只罚 actor（β=0）。")
    report.append("- 评估为单次 200 trials/格，成功率用二项分布近似；镜像 gap 的显著性见 pairs 的 95% CI。")
    report.append("- AMP 未等变；RHL 是 LHR 的镜像 OOD 测试，不等同论文同分布评测。")
    write(os.path.join(run, "T6_report.md"), "\n".join(report) + "\n")

    readme = """# T6 材料包：R0-LHR vs R1（SymLoss）LHR/RHL 评估

- 阶段：T3 + T6（阶段 3/4）；执行人：王；日期：2026-11-19
- 代码版本（生成时 HEAD）：`%s`
- 运行目录（原始产物）：`%s`
- 结论：R0-LHR LHR %s%% / RHL %s%% / gap %s pp；R1 LHR %s%% / RHL %s%% / gap %s pp；
  **对称误差 R0 %s → R1 %s（T6 验收 R1<R0：%s）**。
- 6 项标注：%s

## 目录
```
T6/
├── README.md / T6_report.md
├── manifest.json
├── SHA256SUMS
├── figures/        # 逐条件 5 图 + 对比 3 图
├── eval/           # r0_summary / r1_summary / cells_r0 / cells_r1 / logs
├── videos/         # 12 段 GIF（3 地形 × LHR/RHL × level 2）
├── scripts/        # 评测/聚合/对比/视频/打包脚本
└── ckpt_info.txt   # 两个最终 ckpt 的路径 + sha256（不复制权重）
```
""" % (commit, run, ov["r0_lhr_mean_pct"], ov["r0_rhl_mean_pct"], ov["r0_gap_mean_pp"],
       ov["r1_lhr_mean_pct"], ov["r1_rhl_mean_pct"], ov["r1_gap_mean_pp"],
       ov["r0_sym_err_mean"], ov["r1_sym_err_mean"], "YES" if t6_ok else "NO", ann)
    write(os.path.join(run, "T6_README.md"), readme)

    manifest = {
        "run_id": "s4-20261119-t6-eval",
        "stage": "T3 + T6 (R0-LHR baseline eval + R1 SymLoss 10k eval)",
        "commit": commit,
        "command": {
            "r0_eval": "CONDITION=R0-LHR LOAD_RUN=R0_LHR CKPT_ITER=10000 TAG=r0_lhr MEASURE_SYM=1 bash run_eval_cells_only.sh",
            "r1_eval": "CONDITION=R1 LOAD_RUN=R1 CKPT_ITER=10000 TAG=r1 MEASURE_SYM=1 bash run_eval_cells_only.sh",
            "videos": "run_videos_for_condition.sh (TRIALS=1, STEPS=1001, RECORD_FRAMES=1, level 2)",
            "compare": "compare_r0_r1.py --run-dir workSpace/runs/R0_LHR",
        },
        "config": {"families": ["box", "stair", "gap"], "levels": [1, 2, 3],
                   "difficulty": {"1": 0.2, "2": 0.5, "3": 0.8}, "directions": ["LHR", "RHL"],
                   "trials_per_cell": 200, "terrain_seed": 1, "lhr_tilt_deg": 10.0,
                   "lambda_sym": 0.05, "sym_beta": 0.0, "command_lin_vel_x": 0.6},
        "seed": 1,
        "iterations": {"R0_LHR": 10000, "R1": 10000},
        "gpu": "NVIDIA GeForce RTX 4090",
        "gpu_vram_peak_mib": 700,
        "ckpt": {
            "R0_LHR": {"path": "WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt", "sha256": r0_sha},
            "R1": {"path": "WMP/logs/go2_lhr_example/R1/model_10000.pt", "sha256": r1_sha},
        },
        "videos": sorted(f for f in os.listdir(os.path.join(run, "videos")) if f.endswith(".gif"))
        if os.path.isdir(os.path.join(run, "videos")) else [],
        "eval_success": {"overall": ov, "t6_sym_error_reduced": bool(t6_ok), "rows": rows},
        "annotation_standard": ["condition", "training terrain (LHR)", "model/checkpoint",
                                "eval terrain (LHR or RHL)", "terrain family / level", "trials (200)"],
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    write(os.path.join(run, "manifest_T6.json"), json.dumps(manifest, indent=2, ensure_ascii=False))

    # ---------------- copy into Materials/SE/T6 ----------------
    for f in ("T6_README.md", "T6_report.md"):
        shutil.copy2(os.path.join(run, f), os.path.join(mat, "README.md" if f.endswith("README.md") else f))
    shutil.copy2(os.path.join(run, "manifest_T6.json"), os.path.join(mat, "manifest.json"))

    figdir = os.path.join(mat, "figures")
    os.makedirs(figdir, exist_ok=True)
    for tag in ("r0_lhr", "r1"):
        src = os.path.join(run, "eval_%s_summary/figures" % tag)
        if os.path.isdir(src):
            for f in os.listdir(src):
                shutil.copy2(os.path.join(src, f), os.path.join(figdir, "%s_%s" % (tag, f)))
    src = os.path.join(run, "figures_compare")
    if os.path.isdir(src):
        for f in os.listdir(src):
            shutil.copy2(os.path.join(src, f), os.path.join(figdir, f))

    ev = os.path.join(mat, "eval")
    os.makedirs(ev, exist_ok=True)
    for tag in ("r0_lhr", "r1"):
        s = os.path.join(run, "eval_%s_summary" % tag)
        if os.path.isdir(s):
            shutil.copytree(s, os.path.join(ev, tag + "_summary"), dirs_exist_ok=True)
    for tag, prefix in (("cells_r0", "R0-LHR_"), ("cells_r1", "R1_")):
        dst = os.path.join(ev, tag)
        os.makedirs(dst, exist_ok=True)
        cells = sorted(d for d in os.listdir(os.path.join(run, "eval"))
                       if d.startswith(prefix) and os.path.isdir(os.path.join(run, "eval", d)))
        for d in cells:
            shutil.copytree(os.path.join(run, "eval", d), os.path.join(dst, d), dirs_exist_ok=True)
    logdst = os.path.join(ev, "logs")
    os.makedirs(logdst, exist_ok=True)
    for f in ("eval_r0_lhr_progress.txt", "eval_r1_progress.txt", "videos_r0_lhr.log", "videos_r1.log",
              "t6_pipeline.log", "r1_10k.log", "resume9000.log", "r1_smoke.log",
              "T6_PIPELINE_STATUS.txt", "R1_SMOKE_INFO.txt", "RESUME_INFO.txt"):
        p = os.path.join(run, "logs", f) if f not in ("T6_PIPELINE_STATUS.txt", "R1_SMOKE_INFO.txt", "RESUME_INFO.txt") else os.path.join(run, f)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(logdst, f))

    vd = os.path.join(mat, "videos")
    os.makedirs(vd, exist_ok=True)
    srcd = os.path.join(run, "videos")
    if os.path.isdir(srcd):
        for f in sorted(os.listdir(srcd)):
            if f.endswith(".gif"):
                shutil.copy2(os.path.join(srcd, f), os.path.join(vd, f))

    sct = os.path.join(mat, "scripts")
    os.makedirs(sct, exist_ok=True)
    for f in ("eval_lhr.py", "run_eval_cells_only.sh", "compare_r0_r1.py", "make_compare_figure.py",
              "run_videos_for_condition.sh", "package_t6.py", "aggregate_lhr.py", "make_lhr_figures.py",
              "make_gifs.py", "run_t6_pipeline.sh"):
        for d in (os.path.join(repo, "workSpace/tools/stage3"), os.path.join(repo, "WMP/legged_gym/scripts")):
            p = os.path.join(d, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(sct, f))
                break
    write(os.path.join(mat, "ckpt_info.txt"),
          "R0-LHR: WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt\nsha256: %s\n\n"
          "R1:     WMP/logs/go2_lhr_example/R1/model_10000.pt\nsha256: %s\n" % (r0_sha, r1_sha))

    # SHA256SUMS (relative paths, LC_ALL=C sort)
    files = []
    for root, _, fs in os.walk(mat):
        for f in fs:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, mat)
            if rel == "SHA256SUMS":
                continue
            files.append(rel)
    files.sort()
    with open(os.path.join(mat, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        for rel in files:
            fh.write("%s  %s\n" % (sha256(os.path.join(mat, rel)), rel))
    print("[package] materials=%s files=%d (incl. SHA256SUMS)" % (mat, len(files) + 1))
    print("[package] report=%s/T6_report.md readme=%s/README.md" % (run, mat))


if __name__ == "__main__":
    main()

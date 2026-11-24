# 交接状态（唯一状态源）

更新时间：2026-11-24 21:53 ｜ 代码：`main`，未 push（HEAD 见 `git log`）｜ 机器：4090 跑 R2 10k（T8b）

**当前工作人员：承（2026-11-24 19:08 起）。** 王 的接力到 T8 结束；T8b 由承继续。

**当前阶段：T8b R2 10k 运行中（~4/10000，ETA ~17.9 h）；T8c 5/100-iter + 6 视频 PASS；T10 pipeline 在 R2 10k。**
**下一步：R2 10k 完成 → R2 18 格 → R3 10k → R3 18 格 → T10；状态见 `workSpace/runs/pipeline_to_t10_status.json`，10k 日志 `workSpace/runs/R2/logs/R2_10k_20261124-215219.log`。**

---

## 一、方案版本

以 `reference/复现方案_SWAP轻量版(11月16日优化版)(以此版爲準）.md` 为准（11-07 版已标注「旧版-非必要勿读」）。
四组消融（全部在同一固定 LHR 地形训练，评估分同向 LHR 与镜像 RHL 两套，200 次/格，必须 6 项标注）：

| 组 | 条件 | 状态 |
|---|---|---|
| R0 | 基线 WMP（阶段 3 用固定 LHR 重训 10k，**不是**旧的 R0-pilot） | ✅ |
| R1 | SymLoss 软约束（网络结构不变） | ✅ |
| R2 | 等变世界模型 + 普通 actor-critic | 代码 ✅ / 训练待跑 |
| R3 | 等变世界模型 + 等变 actor-critic | ❌ 代码未写（T8c） |

---

## 二、完成度（一行一阶段，细节看证据）

| 阶段 | 结果 | 证据 |
|---|---|---|
| T0 环境 | ✅ Isaac Gym Preview 4 + torch 2.4.1+cu121（非方案要求的 Preview 3） | `workSpace/runs/stage-0/manifest.json` |
| G0–G3 Go2 迁移 | ✅ `go2_amp` 注册；`check_motion_order.py` ALL PASSED；深度图不撞头 | `reference/go2_migration/`、`go2_depth.png` |
| T1 R0-pilot | ✅ 陈旺 2026-11-08：512env × 10k，22h18m，reward 15.93；slope 93.8 / stair 98.4 / gap 18.2% | `workSpace/runs/stage-1/`（**非 LHR，不进四组表**） |
| T1b+T3 R0-LHR | ✅ 王 2026-11-16～18：固定 10° LHR 从零 10k；18 格 **LHR 72.22% / RHL 52.11% / gap 20.11 pp** | `runs/R0_LHR/`、`Materials/SWAP-lite/T6/` |
| T4–T6 R1 SymLoss | ✅ 王 2026-11-18～20：λ=0.05；18 格 **LHR 78.89% / RHL 58.61% / gap 20.28 pp**；对称误差 **2.33 → 0.74** | `runs/R1/`、`Materials/SWAP-lite/T6/`（含 box 退化分析） |
| T7 Z2 深度编解码器 | ✅ 王 2026-11-21～23：等变单测 22/22；真实 LHR 深度重构 **3.51e-4 vs 5.64e-4**（ratio 0.622）；镜像链残余 3.6e-4 vs 9.1e-1 | `Materials/SWAP-lite/T7/`、`runs/T7/` |
| T8 SE-GRU + 配对潜变量 | ✅ 王 2026-11-23：等变单测 24/24（全链路 1.1e-15）；T7 回归 22/22；R0/R1 参数数 25,236,129 不变 | `Materials/SWAP-lite/T8/`、`runs/T8/` |

> 早期的 T3「WMP 原地形镜像评估」（A/B 组，`Materials/SE/T3/`）用的是 11-07 口径，已被 11-16 的四组口径取代，
> 只作方法学参考，**不进任何四组表/图**。

---

## 三、机器与环境（接手先看这三条）

1. `source ~/miniconda3/etc/profile.d/conda.sh && conda activate wmp`，
   **再 `export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"`** —— `wmp` 环境没有 activate hook，
   少了这句 `gym_38.so` 找不到 `libpython3.8.so.1.0`。
2. WMP 改动只认 `wmp_overlay/`；`WMP/` 是 gitignored 的上游 clone（当前与 overlay 逐字节一致）。
3. 已有 ckpt：`WMP/logs/go2_lhr_example/R0_LHR/model_10000.pt` 与 `WMP/logs/go2_lhr_example/R1/model_10000.pt`
   （**没有** `seed0/` 子目录）。**`R2_smoke/model_5.pt` 已与新 R2 不兼容**（T8 改了 RSSM 键名），
   只能当历史，不要 resume。

---

## 四、下一步（T8b 起，后续同学）

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd ~/B4_2025/SWAP/WMP && export PYTHONPATH=$PWD
```

**1) R2 1k 冒烟（先做，不过就别排 10k；约 2~3 h）**

```bash
MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R2_smoke_1k \
  python train_lhr.py --task=go2_amp_lhr_r2 --headless --num_envs=512 --sim_device=cuda:0
```

盯四件事：①日志 `equiv_encdec=True equiv_rssm=True` ②无 NaN ③reward 不崩 ④显存峰值（≤24 GB）。

**2) R2 全量 10k（约 24 h，从零，不加载任何 ckpt）**

```bash
MAX_ITERS=10000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME=R2 \
  python train_lhr.py --task=go2_amp_lhr_r2 --headless --num_envs=512 --sim_device=cuda:0
```

**3) R2 18 格 LHR/RHL 评估 + 视频（必须带 `TASK`）**

```bash
TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 RUNROOT=runs/R2 \
  bash workSpace/tools/stage3/run_eval_cells_only.sh
TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 \
  bash workSpace/tools/stage3/run_videos_for_condition.sh
```

> **为什么必须带 `TASK`**：世界模型架构（是否 Z2 等变）由**任务名**决定。用默认的 `go2_amp_lhr` 去评 R2 的 ckpt
> 会装配出普通 WMP，`strict=True` 直接报键名不匹配；若有人为了「跑通」改成 `strict=False`，Z2 权重保持随机初始化，
> 结果是假的。`TASK` 默认值是 `go2_amp_lhr`，R0/R1 的老命令行为不变。

**4) 之后**：T8c（SE-MLP actor/critic，代码已写，单测 16/16 PASS；100-iter 冒烟待 1k 结束后跑）→ T9（R3 10k + 四道闸门）→ T10（四组表/图）→ T11（报告/视频）。

**T8c 代码位置**：`wmp_overlay/files/rsl_rl/modules/actor_critic_wmp_se.py`、`wmp_overlay/files/legged_gym/envs/go2/go2_amp_lhr_r3_config.py`；测试 `workSpace/tools/t8c/test_z2policy.py`（16 项 PASS，float64/100 组随机输入）。

---

## 五、风险 / 红线

1. **T8 的代码从未在 CUDA / 真实训练循环里跑过**（使用者明确要求不冒烟）。等变单测是精确的（1e-15），
   但「能不能跑起来」只有 1k 冒烟能回答。
2. **R3 的代码还不存在**：四组消融最关键的「SWAP vs SWAP w/o Eq-Policy」对比靠它，不是训练能补的。
3. **评估必须 6 项标注**（条件 / 训练地形 / 模型 / 评估地形 / 地形难度 / 试验数），LHR 与 RHL **不得平均成一个数**，
   镜像 gap 单独算。
4. **R1 ≠ 等变网络**：它是软惩罚（λ=0.05），报告里不能写成「等变」。
5. `nn.LayerNorm` 对**带符号**置换不可能等变（均值不是符号不变的），`Z2LayerNorm` 会直接报错——写 T8c 时注意。
6. 单 GPU：训练期间不要开第二个 GPU 任务；长训练前先问使用者。

---

## 附：历史细节在哪

- 逐次交接记录：`handoff/logs.md`（只追加）
- 各阶段报告与材料：`/home/ubuntu/B4_2025/Materials/SWAP-lite/{T6,T7,T8}/`
- 重写前的完整版 STATUS（含 11-16～11-20 的过程记录，仅供参考、不再维护）：`handoff/archive/STATUS-20261123-full.md`

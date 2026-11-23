# 交接状态（唯一状态源）

更新时间：2026-11-23 09:30
当前工作人员：**空**（王 2026-11-21～11-23 完成 T7、T8；下一步 T8b：1k 冒烟 → R2 10k，需使用者确认）
当前阶段：**T8 完成（SE-GRU + 配对潜变量）**；R2 等变链路已完整，但**未冒烟**，见 §八

---

## 一、方案版本（重要）

**以 `reference/复现方案_SWAP轻量版(11月16日优化版)(以此版爲準）.md` 为准（11-16 优化版）**。
11-07 版已改名为 `（旧版-非必要勿读）`，不再作准。

11-16 版相对 11-07 版的关键变化：

1. 改为**论文同款四组消融**：R0 基线、R1 SymLoss 软约束、R2 等变世界模型 + 普通 AC、R3 等变世界模型 + 等变 AC。
2. 四组**统一在固定的“左高右低（LHR）”单侧倾斜地形上训练**（倾斜箱/台阶/沟壑）。
3. 评估分两套：**同向 LHR（训练分布内）** 与 **镜像 RHL（右高左低，分布外）**，必须分列；镜像 gap = LHR − RHL。
4. **旧 10k 基线（T1）不是固定 LHR，降级为 R0-pilot**，不进入四组任何表/图/视频。
5. 正式 **R0 = R0-LHR**：阶段 3 用固定 LHR 从零重训 512 env × 10k ≈ 24 h。
6. 评估强制 6 项标注：条件 / 训练地形 / 模型 / 评估地形 / 地形与难度 / 试验数（200 次/格）。
7. 任务板：T1（R0-pilot，已完成）→ **T1b（R0-LHR 重训）→ T3（LHR/RHL 评估脚本）** → T4/T5（symmetry.py + SymLoss）→ …

## 二、历史摘要（已完成）

| 阶段 | 结果 | 证据 |
|---|---|---|
| T0 环境 | ✅ 通过（Isaac Gym Preview 4 路线） | `workSpace/runs/stage-0/manifest.json` |
| G0–G3 Go2 迁移 | ✅ 通过 | `go2_amp` 注册；`check_motion_order.py` ALL CHECKS PASSED；`go2_depth.png` |
| T1 基线 10k（**现记 R0-pilot**） | ✅ 完成（陈旺 2026-11-08）：512 env × 10k，22h18m，reward 15.93，0 nan；slope 93.8% / stair 98.4% / gap 18.2% | `workSpace/runs/stage-1/`、`Materials/SE/`、ckpt `WMP/logs/go2_amp_example/go2_base512/model_10000.pt`（sha256 `46cbef12…`） |
| T3 镜像评估（旧口径 A+B） | ✅ 完成（王 2026-11-12）：A 组 WMP 原地形镜像掉点≈0（地形对称）；B 组单侧横坡 OOD 无方向性掉点；修复 trimesh 绕序 bug | `workSpace/runs/s3-20261112-1620-mirror-eval/`、`Materials/SE/T3/`、commit `c833743` |
| 备份 | ✅ U 盘 `SWAP-backup-20261112-1809`（T3，582 文件，SHA 全过）；另有 `SWAP-backup-20261120-1900` / `-1930`（T6 阶段，logs 原先记“待做”，未在机核验）；**T7 由使用者 2026-11-23 手动备份（目录名未记录）** | U 盘 `/media/ubuntu/__/` |
| **T7 Z2 等变深度编解码器** | ✅ 完成（王 2026-11-21～11-23）：等变单测 22/22（≤5.1e-15）；真实 LHR 深度重构 3.51e-4 vs 原版 5.64e-4（ratio 0.622）；镜像链残余 3.6e-4 vs 9.1e-1；R2 任务 5-iter 冒烟 PASS | `wmp_overlay/files/dreamer/z2equiv.py`、`workSpace/runs/T7/`、`Materials/SWAP-lite/T7/`（25 文件，SHA256SUMS OK） |
| **T8 SE-GRU + 配对潜变量** | ✅ 完成（王 2026-11-23，**按要求未冒烟**）：等变单测 24/24（≤1.1e-15，含全链路 1.1e-15）；T7 回归 22/22；R0/R1 参数数与模块构成不变 | `workSpace/runs/T8/logs/`、`Materials/SWAP-lite/T8/`（6 文件，SHA256SUMS OK） |

> 注意：T1 的旧 10k 与旧 T3 评估都**不是固定 LHR 口径**，从本轮起只作 R0-pilot/方法学参考，**不得进入四组消融表**。

## 三、本轮：阶段 3（王，2026-11-16，进行中）

- 方案口径（用户 2026-11-16 确认）：
  - LHR = **固定 10° 左高右低横向坡度**叠加三类 WMP heightfield 地形：**平台箱（climb 升高平台）/ 上行楼梯（stairs up）/ 沟壑（gap）**；训练三类各 1/3、课程 10 档；方向固定、不随机左右翻转。
  - 评估：3 地形 × 3 难度（level 1/2/3 = 特征难度 0.2/0.5/0.8）× 2 方向（LHR / RHL=np.fliplr）× **200 次/格 = 18 格**。
  - 训练：512 env × 10k 从零（**不加载 R0-pilot checkpoint**），约 22~24 h；另做 1k 冒烟。
- 本轮提交：`8cab403`（代码 + 11-16 方案重命名 + STATUS/logs）；工作区干净，未 push。
- 本轮实现（代码，overlay 为准）：
  - `legged_gym/utils/lhr_terrain.py`（LHRTerrain：训练/评估两用；固定 LHR 横坡；RHL 镜像；方向与指纹校验）
  - `legged_gym/envs/go2/go2_amp_lhr_config.py` + `legged_gym/envs/__init__.py` 注册 `go2_amp_lhr`
  - `train_lhr.py`（训练入口；训练前打印/保存高度场可视化，确认 LHR 方向固定）
  - 脚本归档：`workSpace/tools/stage3/`（训练链、显存守卫 watcher、CPU 不变量测试、上传检查；运行中副本在 `/tmp/`）
- **T3 评估工具链（已就绪，CPU 合成数据自测 PASS）**：`eval_lhr.py`（3 地形 × 3 难度 × LHR/RHL × 200 次，输出带 6 项标注）+ `aggregate_lhr.py`（18 格完整性 / 镜像对 / 训练曲线 / manifest）+ `make_lhr_figures.py`（5 张图）；工具归档在 `workSpace/tools/stage3/`；训练完成后运行 `eval_lhr.py` 写 `workSpace/runs/R0_LHR/eval/`，再 `aggregate_lhr.py --run-dir workSpace/runs/R0_LHR`。
- 训练产物：`workSpace/runs/R0_LHR/`（含 smoke + 正式 10k；checkpoint 依方案命名为 `R0_LHR/seed0/model_10000.pt`）
- 运行中训练：**训练已武装、尚未启动**——共享 4090 当前被**另一位同学的项目**占用（`/home/ubuntu/桌面/WMP-master` 的 `go2_amp --run_name=go2_stair`，约 19.9 GB / 24 GB）。已部署显存守卫 watcher，GPU 连续 3 次空闲 ≥18 GB 时**自动启动**训练链（见 §四）。
- 本轮剩余（训练完成后由下一位/下一会话执行）：LHR/RHL 18 格评估（`eval_lhr.py`）、图表/视频/manifest、T3 报告与 Materials、四组表基线列。

## 四、运行中训练登记（夜间/长训练）

- **运行中训练：R1 SymLoss 10k**（run_id `s4-20261118-2146-r1-10k`）
  - 启动 2026-11-18 21:46:35；PID 见 `logs/r1_10k.pid`；预计完成 **2026-11-19 约 15:00**（约 17 h）
  - 命令：`MAX_ITERS=10000 MAX_ENVS=512 SAVE_INTERVAL=500 RUN_NAME=R1 LAMBDA_SYM=0.05 SYM_BETA=0.0 python train_lhr.py --task=go2_amp_lhr_r1 --headless --num_envs=512 --sim_device=cuda:0`
  - 监控：`tail -f workSpace/runs/R0_LHR/logs/r1_10k.log`
  - ckpt：`WMP/logs/go2_lhr_example/R1/model_*.pt`（每 500 步）；最终 `model_10000.pt`
  - 屏幕上已开终端实时显示该日志（关闭窗口不影响训练）
- **已完成（2026-11-18）**
  - R0-LHR 续训 PASS：`seed0/model_10000.pt`，sha256 `53b55ee9e6a5bfc3cb2437d020612774cc065f2c00893f70ce4120450e6789c2`；`RESUME_INFO.txt`
  - R1 1k 冒烟 PASS：rc=0、nan=0、reward 10.81、ckpt `R1_smoke_model_1000.pt`（sha `2b93ecb8…`）；注意 sym error 0.44→0.87（1k 内上升，10k 后与 R0 对比）
- **评估（推迟到 11-19）**
  - 18 格 LHR/RHL 评估首次尝试失败：备份文件 `model_9000_origin.pt` 被当成最新 ckpt + `summary.json` 未指定 UTF-8 编码
  - 已修复：备份移到 `runs/R0_LHR/backup/`；`eval_lhr.py` 用 `re` 解析 `model_(\d+)` 并给 `summary.json`/`trials.jsonl` 加 `encoding='utf-8'`
  - 单格 200 次实测 PASS（R0-LHR box/L1/LHR 200/200，vram 683 MiB，41s~123s 视并发而定）
  - 明天 GPU 空闲后：18 格（约 13~15 min）+ 6 段视频（约 15 min），R0、R1 各一套

## 四之二、会话暂停记录（2026-11-16 11:15）

- 用户要求**暂停自动续跑**（本会话结束）。已完成：阶段3 代码/LHR 地形/训练链/评估工具链，全部 CPU 验证并提交（HEAD `eb09b4b`）。
- **后台 watcher 仍在运行**（PID 见 `workSpace/runs/R0_LHR/logs/watcher.pid`）：GPU 连续 3 次空闲 ≥18 GB 时会自动启动链式训练（集成→1k→10k R0-LHR）。训练由它自动开始，不需要人工守着。
- 下次开工顺序：①看 `workSpace/runs/R0_LHR/logs/watcher.log` 与 `chain.log`、`full.log`；②训练完成后跑 `bash workSpace/tools/stage3/run_lhr_eval_matrix.sh`（18 格 LHR/RHL + 6 视频 + 聚合/图）；③填阶段3 报告与 `Materials/SE/`，更新 STATUS/logs，git 提交（署名 王，2026-11-16）。
- 未做：训练监控、LHR/RHL 评估、报告/Materials、U 盘备份（本轮未做）。

## 四之三、2026-11-18 事件与阶段 4 进展

- 事件：11-18 09:51~09:53 重复启动训练（chain + 手动 10k）导致 OOM，11-17 起跑到 `model_9000.pt` 的 10k 进程死亡；已按用户确认的**方案 A** 从 `model_9000.pt` 续训 1000 步（见 §四）。
- 阶段 4（R1 SymLoss）代码（已提交，overlay 为准）：
  - `rsl_rl/utils/symmetry.py`：观测/历史/动作/高度图镜像规则（Go2 关节置换 `[3,4,5,0,1,2,9,10,11,6,7,8]` + hip 取负）、`symloss_actor`、`sym_error_actor`。
  - `rsl_rl/algorithms/amp_ppo.py`：`L_sym = lambda_sym * mean((mu(F(o),h) - F_a(mu(o,h)))^2)`，`h` 固定且不镜像（plan 口径）；可选 `sym_beta` 价值项（默认 0）；新增参数 `symloss_enabled/lambda_sym/sym_beta`。
  - `rsl_rl/runners/wmp_runner.py`：训练日志打印 `SymLoss` / `Sym error`，TensorBoard 记录 `Loss/sym*`。
  - `legged_gym/envs/go2/go2_amp_lhr_r1_config.py` + 注册 `go2_amp_lhr_r1`（R1：同 LHR 地形/同网络，仅 loss 变）。
  - `train_lhr.py`：支持 `LAMBDA_SYM` / `SYM_BETA` 覆盖（1k 冒烟调参用）。
- 单测：`workSpace/tools/stage3/test_symloss.py`，**24 项全部 PASS**（F(F)=x、各分量镜像符号、关节置换+hip 取负、高度图 y 翻转、对称≈0/不对称>0、梯度回到 actor）。
- R1 配置：`lambda_sym=0.05`、`sym_beta=0`（计划 0.01~0.1 起点；1k 冒烟看对称误差是否下降且 reward 不崩，再定 10k 用值）。
- 待办：R1 1k 冒烟（resume 完成后）→ R1 10k（下一阶段）→ T3 18 格 LHR/RHL 评估（R0-LHR 完成后）。

- 2026-11-18 晚更新：R0-LHR 续训完成（model_10000，sha 53b55e…）；R1 1k 冒烟 PASS；R1 10k 已启动（预计 11-19 ~15:00）；R0 基线评估 bug 已修并单格验证，正式 18 格评估改 11-19。\n- 2026-11-19 18:20 T6 流水线已布置：等待 R1 10k 结束后自动执行 R0/R1 各 18 格 LHR/RHL 评估（MEASURE_SYM 记录对称误差）+ 12 段视频/GIF + 对比图 + Materials/SWAP-lite/T6 打包（README/报告/manifest/SHA256SUMS）+ STATUS/logs 更新与提交。脚本：`workSpace/tools/stage3/run_t6_pipeline.sh`。
- 2026-11-19 18:25 目录分离：**R1 独立到 `workSpace/runs/R1/`**（ckpt/logs/eval/videos），跨条件对比与材料构建放 **`workSpace/runs/T6/`**；R0 目录只保留 R0 产物。T6 流水线已按新目录重挂（自动等待 R1 10k → 两套 18 格评估 + 12 视频 + Materials/SWAP-lite/T6 + 提交）。
- 2026-11-19 T6 完成（11-20 验收补跑对比/材料）：R0-LHR 18 格、R1 18 格 LHR/RHL 评估（200 次/格、6 项标注、对称误差）、12 段视频/GIF、对比图与 Materials/SWAP-lite/T6 材料包。
  - R0 运行目录：`workSpace/runs/R0_LHR/`；R1 运行目录：`workSpace/runs/R1/`；对比/材料构建：`workSpace/runs/T6/`；材料包：`/home/ubuntu/B4_2025/Materials/SWAP-lite/T6/`。
  - 总体：R0 LHR 72.22% / RHL 52.11% / gap 20.11 pp；R1 LHR 78.89% / RHL 58.61% / gap 20.28 pp；对称误差 R0 2.3300 → R1 0.7400（T6 验收 R1<R0：YES）。
- T6 验收细节（2026-11-20）：对称误差 R0 2.33 → R1 0.74（−68%，**通过**）；镜像 gap 整体 20.11 → 20.28 pp（+0.17 pp，**未降低**）。分地形：`stair` 36.0→5.0 pp（大幅改善）、`gap` 6.0→6.2 pp（持平）、`box` 18.3→49.7 pp（R1 的 RHL 从 80.2% 掉到 44.8%，退化明显，需在 T7/报告中分析）。R1 绝对成功率 LHR 78.89% / RHL 58.61%，均高于 R0（72.22% / 52.11%）。
- 2026-11-20 18:50 T6 报告已补充：§3.3 对称误差口径（动作空间局部一致性，h 固定不镜像）与成功率镜像 gap 的区别（box/stair/gap × LHR/RHL 分列：对称误差三个地形都降；成功率 gap 仅 stair 改善）；§3.4 box 退化分析（L3 RHL 仅 17.5%，160/200 fail_flipped；L2 RHL 重跑 52.0% vs 原 55.0%、R0 82.0% vs 83.0% → 真实可复现）；§3.5 T6 验收（对称误差通过、gap 未整体改善）。材料：`Materials/SWAP-lite/T6/T6_report.md`、`T6_box_analysis.md`、`figures/fig_compare_sym_error.png`。
- 2026-11-20 19:10 材料目录修正：T6 从 `Materials/SE/T6` 移到 `Materials/SWAP-lite/T6`（`Materials/SE/` 是上一位同学的材料区，不再混放）；备份将包含整个 `Materials/SE/` + 我们的 `Materials/SWAP-lite/T6/`。
## 五、下一步（T8b 起）

1. **先跑 1k 冒烟**（GPU 约 2~3 h，**启动前先问使用者**）：
   ```bash
   MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R2_smoke_1k \
     python train_lhr.py --task=go2_amp_lhr_r2 --headless --num_envs=512 --sim_device=cuda:0
   ```
   看：①日志两行 `equiv_encdec=True equiv_rssm=True` ②无 NaN ③reward 不崩 ④显存峰值。
   **注意**：T7 的 `R2_smoke/model_5.pt` 已与新 R2 不兼容（RSSM 键名变了），不要 resume，从零跑。
2. **T8b：R2 全量 10k + 18 格 LHR/RHL 评估**（约 24 h + 评估），与 R0-LHR 比镜像 gap 与重构误差趋势；
   这才是回答「等变有没有用」的实验，T7/T8 的等变单测只证明实现正确，**没有性能结论**。
   **评估必须带 `TASK`**——世界模型架构由任务名决定，用错任务会装配出普通 WMP 而加载 R2 ckpt 失败
   （已给 `run_eval_cells_only.sh` / `run_videos_for_condition.sh` / `run_lhr_eval_matrix.sh`
   加 `TASK="${TASK:-go2_amp_lhr}"`，默认值保持 R0/R1 可复现）：
   ```bash
   # R2：18 格 LHR/RHL + 视频（各 200 次/格，6 项标注）
   TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 RUNROOT=runs/R2 \
     bash workSpace/tools/stage3/run_eval_cells_only.sh
   TASK=go2_amp_lhr_r2 CONDITION=R2 LOAD_RUN=R2 CKPT_ITER=10000 TAG=r2 \
     bash workSpace/tools/stage3/run_videos_for_condition.sh
   ```
   R0/R1 的老命令不带 `TASK` 即可，行为与之前完全一致。
3. **T8c：SE-MLP actor/critic（R3 用）**，`h` 走 `F_l(h)` 不再固定；全链路等变测试 + 1k 冒烟。
   提示：`nn.LayerNorm` 对**带符号**置换不可能等变（均值不符号不变），`Z2LayerNorm` 会直接报错。
4. 之后 T9（R3 10k + 4 道闸门）、T10（四组消融/画图）、T11（报告/视频）。
5. 训练登记按 §四 格式（run_id / 命令 / 预计完成 / 监控命令）；评估必须 6 项标注，R0-pilot 不得混入。

## 六、风险 / 约束

- 单 GPU：训练期间禁止任何其他 GPU 任务。
- LHR 方向必须训练前可视化确认（左高右低、不随机翻转）；否则 10k 白跑。
- 10k ≈ 22~24 h，若中途崩溃：保留日志与最近 ckpt，记入 logs 后再决定续训/重跑。
- 本轮**未做**：10k 之后的评估/报告/材料（按用户指示“进入训练阶段后即可退出”）。
- U 盘备份：本轮结束需补做（参照 `AGENTS.md` §6，新日期目录，不覆盖 11-12 备份）。

## 七、T7 完成：Z2 等变深度编码器/解码器（王，2026-11-21～11-23）

- 目标（任务板 T7）：用 Z2 等变卷积替换 WMP 深度编码器/解码器；验收 = 等变测试 + 重构误差不崩。
- 实现（**以 `wmp_overlay/files/` 为准**）：
  - `dreamer/z2equiv.py`（新，512 行）：`Z2Conv2d / Z2ConvTranspose2d / Z2Linear / Z2ImgChLayerNorm /
    Z2ConvEncoder / Z2ConvDecoder` + 群作用工具。手写、不依赖 escnn；权重**每次前向投影**到对称约束
    `W[pout(o),c,d] = W[o,pin(c),flip_w(d)]`，所以 `state_dict` 形状与原版完全一致（18,160,001 条目）。
  - `dreamer/networks.py`：`MultiEncoder/MultiDecoder` 增加 `equiv` 开关，**默认 False → R0-LHR/R1 逐位不变**；
    顺手修掉上游 `ConvEncoder.forward` 的 `obs -= 0.5`（原地改输入，会污染评估脚本的数据）。
  - `dreamer/models.py` + `rsl_rl/runners/wmp_runner.py`：`equiv_encdec` 由**任务配置**传入世界模型
    （架构与任务绑定，ckpt 重载不会错配）。
  - `legged_gym/envs/go2/go2_amp_lhr_r2_config.py` + `envs/__init__.py`：注册 `go2_amp_lhr_r2`（R2）。
- 工具（`workSpace/tools/t7/`）：`run_t7.sh`（一键 tests/dump/recon）、`test_z2equiv.py`、`dump_depth.py`、
  `check_recon.py`、`check_wm_train.py`、`check_r2_ckpt.py`、`make_t7_figures.py` + 2 个 debug 脚本。
- 验收结果（**全部 PASS**）：
  - 等变单测 22/22：各层 ≤8.9e-16，编码器/解码器/往返 ≤5.1e-15，`F(F(x)) = x`，
    对照组原版编码器 3.786（证明测试有区分力）。
  - 真实 LHR 深度 3840 帧 / 1500 步 / 3 seeds：Z2 重构 MSE **3.51e-4** vs 原版 **5.64e-4**（ratio 0.622），
    预测均值基线 1.04e-1；镜像输入重构误差差 **1.2e-9**（原版 8.8e-4）。
  - 镜像链残余 max：Z2 **3.6e-4** vs 原版 **9.1e-1**。
  - `WorldModel._train` 离线冒烟：两条件权重均获梯度（Adam 首步位移 = lr）；R2 任务 5 iter 冒烟 61440 步无 NaN。
  - ckpt 隔离：R2 与 R0-LHR 的深度 CNN 权重键名各 11 个不相交，`strict=True` 双向报错。
    **禁止 `strict=False` 加载**，否则会静默跳过这 11 个等变权重。
- 证据：`workSpace/runs/T7/`（`depth_samples.npy`、`recon_summary.json`、`logs/`）；
  材料包 `/home/ubuntu/B4_2025/Materials/SWAP-lite/T7/`（25 文件，SHA256SUMS OK）。
- 报告：`Materials/SWAP-lite/T7/T7_report.md`（含约束推导、6 个坑、给 T8 的接口约定）。
- 备份：U 盘上已有 11-12（T3）、11-20 19:00 / 19:30（T6）三份；**T7 由使用者 2026-11-23 手动备份**
  （目录名未记录，机内无法核验；T7 备份内容应为 `repo.bundle` + `wmp_overlay/` + `Materials/SWAP-lite/T7` + `workSpace/runs/T7`）。
- 未做：R2 全量 10k + 18 格评估（T8b）、SE-GRU/配对潜变量（T8）、`torch.compile` 与权重投影的兼容性未实测。
- **给 T8 的关键约定**：编码器输出用「镜像交错配对」展平，使**嵌入向量上的群作用恰为相邻两维交换**；
  T8 的潜变量配对必须沿用这一约定，否则编码器等变与 RSSM 等变接不上，全链路等变测试会失败。

## 八、T8 完成：SE-GRU + 配对潜变量（王，2026-11-23，**未冒烟**）

- 目标（任务板 T8）：RSSM 的时序部分等变化——配对潜变量 + SE-GRU + SE prior/posterior。
- 实现（**以 `wmp_overlay/files/` 为准**）：
  - `dreamer/z2equiv.py`：把「纯对交换」推广为 **`Sym`（带符号置换，构造时强制校验对合）**；
    `Z2Linear` 支持任意置换/块交换/带符号作用；新增 `Z2LayerNorm`；新增 `go2_prop_action` /
    `go2_action_stack` / `stoch_action` / `feat_action`；`Z2ConvDecoder` 新增 `feat_act`（潜变量作用）。
  - `dreamer/networks.py`：`RSSM(equiv=)`、`GRUCell(equiv=)`、`MLP(equiv=)`、`MultiEncoder(mlp_act=)`、
    `MultiDecoder(feat_perm=)`；`obs_step` 透传 `sample`（原先 `sample=False` 仍会采样）。
  - `dreamer/models.py`：`equiv_rssm` 开关；prop 动作、feat 复合作用在此装配。
  - `rsl_rl/runners/wmp_runner.py`：`equiv_rssm` 由任务配置传入并打印。
  - `legged_gym/envs/go2/go2_amp_lhr_r2_config.py`：**R2 = `equiv_encdec=True` + `equiv_rssm=True`**。
- 潜变量约定（与 §七 T7 的嵌入约定对齐）：`dyn_stoch=32` 个 categorical 按 (i, i^1) **块交换**
  （展开成 1024 维即块大小 32），`dyn_deter=512` 相邻成对，`get_feat` 1536 维用复合作用。
- 验收（单测，CPU，float64）：
  - 24/24 PASS：各层/块 ≤1.1e-15；prop33 作用与 `symmetry.mirror_obs(obs)[53:86]` **完全一致**；
    `GRUCell` 1.1e-16；`img_step` 3.3e-16；`obs_step` 后验/先验 2.8e-16 / 3.3e-16；
    对照组普通 RSSM 1.48（证明测试有区分力）。
  - **全链路**：`encoder(F obs)` 5.6e-15 / 3 步后验 1.5e-15 / `get_feat` 5.8e-16 /
    `decoder(feat)` 1.1e-15。
  - T7 回归 22/22；R0/R1：无 Z2 模块、参数数 25,236,129 不变。
- 证据：`workSpace/runs/T8/logs/`；材料包 `/home/ubuntu/B4_2025/Materials/SWAP-lite/T8/`（6 文件，SHA256SUMS OK）。
- 报告：`Materials/SWAP-lite/T8/T8_report.md`（含 LayerNorm 的数学限制、5 个坑、给 T8b/T8c 的接口）。
- **未做**：按使用者要求**本轮不做冒烟**；R2 10k 与 18 格评估（T8b）、SE-MLP actor/critic（T8c）。
  **T8 只证明实现正确，没有任何性能结论。**

## 九、复现包的完成度（2026-11-23 自评，给下一位）

按 11-16 方案的「四档指标」：

| 档位 | 内容 | 状态 |
|---|---|---|
| 保底 | R0-LHR 基线 + 同向/镜像评估 | ✅ 完成（18 格 × 200，gap 20.11 pp） |
| 标准 | R1 SymLoss + R2 等变世界模型 | R1 ✅；**R2 代码完成（T7+T8），10k 与评估待跑** |
| 冲刺 | R3 等变世界模型 + 等变 Actor-Critic | ❌ **T8c（SE-MLP actor/critic）代码还没写** |
| 游刃有余 | 爬高/跳远全量 | ❌ 未开始（可选，方案允许砍） |

**分工（2026-11-23 使用者确认）**：T8 之后的 T8c / T9 / T10 / T11 全部由后续同学接手，王 的接力到此结束；接手人可以直接从 §五 的命令开始，不需要等任何人。

所以：**冒烟 + R2 10k 跑完只到「标准」档**，还差
1. **T8c**：SE-MLP actor/critic（`h` 走 `F_l(h)`、不再固定）+ 全链路等变单测（**代码活，不是训练活**）；
2. **T9**：R3 从零 10k + 四道闸门（G6A-0..3）；
3. **T10**：四组消融表/图（R0-LHR / R1 / R2 / R3，LHR 与 RHL 分列，镜像 gap 单独算）；
4. **T11**：最终报告 + 视频 + README。

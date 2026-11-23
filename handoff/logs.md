# 交接日志（只追加，不写细节）

2026-10-26 22:00 | workflow-v2 | MAPO | 工作流重构：AGENTS.md + handoff/ + wmp_overlay/；T0 待实验室验证 | next: 00-env | commit: workflow-v2 | backup: 待做
2026-10-28 16:31 | stage-0 | 陈旺 | T0 三条验收通过（Preview 4 + torch 2.3.1 路线，显存峰值 8946 MiB） | next: 由使用者决定 | commit: a4f099c | backup: 待做
2026-10-28 17:41 | stage-0.5 | 陈旺 | Go2 迁移 G0-G3 完成；300 iter 短训练 reward 0.72→1.99、无 nan；play 可加载；遗留站立不稳/WASD 未实现 | next: teleop + 长训练 | commit: 待提交 | backup: 待做
2026-11-05 20:51 | stage-0.5 | 陈旺 | 长训练 899/2000 手动停止；reward 0.02→11.16 无 nan；play iter800 total_reward 4.07（400=2.91, 600=1.98）；最佳 ckpt 已存 best_ckpt/ | next: 续训+三地形评估+视频 | commit: 待提交 | backup: 待做
2026-11-08 13:09 | T1 | 陈旺 | 基线 512env×10k iter 完成（22h18m，reward 15.93，无 nan）；slope 93.8% / stair 98.4% / gap 18.2%；材料见 Materials/SE | next: T2/T3 | commit: 待提交 | backup: 待做
2026-11-12 17:55 | T3 | 王 | 镜像评测 A 组(WMP 原地形)掉点≈0——WMP 地形左右对称、任务卡退出门槛不成立；B 组单侧横坡(OOD)无方向性掉点(7/9 mirror 更好，唯一明显 ramp_gap 5° +14pp)；T1 复现 3 次全部 ±5pp 内；修掉 trimesh 绕序 bug（假掉点 64.5pp→修复后 0pp） | next: T4/T5（对称变换+SE-MLP，先 CPU 单测）；或单侧倾斜地形重训 R0 后再严格对标 Fig.3 | commit: c833743 | backup: SWAP-backup-20261112-1809
2026-11-16 11:10 | T1b | 王 | 阶段3 开工：实现 LHR 训练地形（固定10°左高右低 + 平台箱/上行楼梯/沟壑，overlay）+ go2_amp_lhr 任务 + train_lhr 入口 + 链式训练脚本；CPU 不变量测试全部 PASS；共享 4090 已被他人项目占用（19.9GB），训练未启动，已武装显存守卫 watcher 自动等待 | next: 训练自动启动后监控集成/1k/10k；完成后跑 LHR/RHL 18格评估（T3） | commit: 8cab403 | backup: 待做
2026-11-18 10:50 | stage-3/4 | 王 | R0-LHR 续训中（model_9000→10000，预计 12:20）；阶段4 R1 SymLoss 代码+单测 24 项 PASS，已部署 resume 完成后自动跑 R1 1k 冒烟 | next: R1 1k 冒烟验收 → R1 10k；T3 18 格评估 | commit: 5c4ae4f | backup: 待做
2026-11-18 22:00 | stage-3/4 | 王 | R0-LHR 续训完成（model_10000 sha 53b55e…）；R1 1k 冒烟 PASS（rc0/nan0/reward10.81）；R1 10k 已启动（λ=0.05，预计 11-19 ~15:00）；R0 基线 18 格评估因 ckpt 备份命名+UTF-8 bug 中止，已修复并单格 200/200 验证，改 11-19 正式评 | next: 11-19 评 R0（18格+6视频）→ R1 训完评 R1 → 四组表/报告/Materials | commit: c7b80a5 | backup: 待做
2026-11-20 18:30 | stage-3/4 | 王 | T6 验收：R0-LHR 18格 + R1 18格 LHR/RHL 评估（200次/格、6项标注、对称误差）+ 12段视频/GIF + Materials/SWAP-lite/T6（219 files, SHA256SUMS OK）；目录已分开 runs/R0_LHR、runs/R1、runs/T6；总体 R0 LHR 72.22%/RHL 52.11%/gap 20.11 pp，R1 LHR 78.89%/RHL 58.61%/gap 20.28 pp；对称误差 R0 2.3300→R1 0.7400（R1<R0: YES） | next: T7 SE-CNN（R2） | commit: 05ce299 | backup: 待做
2026-11-23 09:15 | T7 | 王 | Z2 等变深度编码/解码器完成：等变单测 22/22 PASS（层≤8.9e-16、编解码/往返≤5.1e-15、对照组原版 3.786）；真实 LHR 深度 3840 帧×1500 步×3 seeds 重构 3.51e-4 vs 原版 5.64e-4（ratio 0.622）；镜像链残余 3.6e-4 vs 9.1e-1；WM 训练路径/ckpt 隔离/R2 5-iter 冒烟 PASS；Materials/SWAP-lite/T7（25 文件，SHA256SUMS OK） | next: T8 SE-GRU + 配对潜变量 | commit: 64aaa6c | backup: 待做

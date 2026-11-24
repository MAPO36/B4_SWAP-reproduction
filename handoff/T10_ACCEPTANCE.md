# T10 最终验收清单

- 更新时间：2026-11-24 22:02
- 执行人：承
- 用途：T10 结束时逐项核对；未打勾即未完成。

## T8b（R2）

- [x] R2 1k PASS：`workSpace/runs/T8b/smoke_validation.json`（7/7，VRAM 17660 MiB）
- [x] `model_1000.pt` 存在
- [ ] R2 10k `model_10000.pt` + `R2_10k_validation.json`（10000/10000，7/7）
- [ ] R2 18 格 `overall.csv`：LHR/RHL 分列，9 对，200 trials/格
- [ ] R2 6 段视频（box/stair/gap × LHR/RHL）

## T8c（R3 策略）

- [x] 18/18 CPU 等变/float32 单测：`Materials/SWAP-lite/T8c/logs/t8c_policy_tests_20261124.log`
- [x] R3 5-iter PASS：`workSpace/runs/T8c/R3_smoke5_validation.json`
- [x] R3 100-iter PASS：`workSpace/runs/T8c/R3_smoke100_validation.json`
- [x] R3 100-iter 6/6 视频 + GIF：`workSpace/runs/T8c/videos_r3_smoke100/`

## T9（R3 10k + 评估）

- [ ] R3 10k `model_10000.pt` + `R3_10k_validation.json`（10000/10000，8/8，含 policy_class）
- [ ] R3 18 格 `overall.csv`：LHR/RHL 分列，9 对，200 trials/格
- [ ] R3 6 段视频

## T10（四组表/图）

- [ ] `workSpace/runs/T10/four_group_table.csv` 无 pending，4 行
- [ ] `four_group_table.md` 含 LHR/RHL 分列与 gap
- [ ] `four_group_lhr_rhl.png`、`four_group_mirror_gap.png`
- [ ] `Materials/SWAP-lite/T10/T10_report.md`（finalizer 生成）
- [ ] R0/R1/R2/R3 四行齐全；R2/R3 不为 0/缺省

## 交接

- [ ] `handoff/STATUS.md` 当前工作人员清空，证据路径写入
- [ ] `handoff/logs.md` 追加一行
- [ ] T8b/T8c/T10 材料包 `SHA256SUMS` 校验通过
- [ ] git commit（WIP 也可），不 push
- [ ] 提醒使用者 U 盘备份

## 阻断条件

- 任一 10k 未到 10000 iter / 无 PASS
- 18 格不是 200 trials/格，或 LHR/RHL 被平均
- 表/图有 pending 或把缺失值当 0
- 视频缺失但未在报告中说明

工作署名：承

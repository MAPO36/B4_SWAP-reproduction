# T10 交接（已改为逐阶段，不再自动编排）

- 更新时间：2026-11-27 21:40
- 当前工作人员：承
- **2026-11-25 20:10：使用者要求按指导书逐阶段开发，不要直接冲到 T10。已停止 `run_to_t10.py`（PID 17338）。**
- **2026-11-26 19:57：R2 18 格 + 6 视频完成（LHR 81.89 / RHL 79.56 / signed gap 2.33 / abs 16.33；18/18 cells PASS）。**
- **2026-11-27 21:07：R3 10k PASS（8/8，final reward 15.68，VRAM 17624 MiB，21 ckpt）。**
- **2026-11-27 21:29：R3 18 格 + 6 视频完成；LHR 86.22 / RHL 85.67 / signed gap 0.56，但 gap L3 0/0。**
- **2026-11-27 21:40：T10 四组表/图/报告完成；R3 aggregate 最优但 gap L3 回归。**
- **下一步：R3 18 格 + 6 视频（需使用者确认）；之后 T10；不自动串联。**
- **不要重新启动 `run_to_t10.py`。** 下面按任务卡逐段执行。

## 当前状态

- T8b 1k：PASS（7/7，VRAM 17660 MiB）
- T8c 5/100-iter + 6 视频：PASS
- **R2 10k：PASS**（7/7，10000 iter，final reward 13.2，VRAM 17613 MiB，21 个 ckpt）
- R2 10k 验收：已完成
- R2 18 格 + 6 视频：已完成
- R3 10k：PASS
- R3 18 格：完成
- T10：完成（含 gap L3 caveat）

## 下一步（按顺序，每段完成后向使用者复述并确认）

1. 等 R2 10k 结束，检查 `model_10000.pt` 与 PASS 行：
   ```bash
   python3 workSpace/tools/t8b/validate_smoke.py      --log workSpace/runs/R2/logs/R2_10k_*.log      --vram workSpace/runs/R2/logs/vram_R2_10k_*.csv      --ckpt-dir WMP/logs/go2_lhr_example/R2      --expect-iters 10000 --checkpoint-every 500      --out workSpace/runs/R2/R2_10k_validation.json
   ```
2. 向使用者确认后再跑 R2 18 格 + 视频：
   ```bash
   bash workSpace/tools/t8b/run_r2_eval.sh
   ```
3. 向使用者确认后再跑 R3 10k：
   ```bash
   CONFIRM=YES bash workSpace/tools/t9/run_r3_10k.sh
   ```
4. R3 10k 验收通过后，再确认 R3 18 格：
   ```bash
   bash workSpace/tools/t9/run_r3_eval.sh
   ```
5. 四组数据齐全后再做 T10：
   ```bash
   python workSpace/tools/t10/make_four_group_table.py      --run R0=workSpace/runs/R0_LHR --run R1=workSpace/runs/R1      --run R2=workSpace/runs/R2 --run R3=workSpace/runs/R3      --out workSpace/runs/T10
   python workSpace/tools/t10/finalize_t10.py      --table workSpace/runs/T10/four_group_table.csv      --draft ../Materials/SWAP-lite/T10/T10_report_draft.md      --out ../Materials/SWAP-lite/T10/T10_report.md
   ```

## 监控 / 停止

```bash
cat workSpace/runs/pipeline_heartbeat.json   # 只读心跳
tail -f workSpace/runs/R2/logs/R2_10k_*.log
kill $(cat /tmp/R2_10k.pid)                  # 仅在需要时停当前训练
```

## 注意

- 10k 级训练前必须让使用者确认。
- 同一时间只允许一个 GPU 训练。
- 不再自动串联到 T10；T10 只在 R2/R3 评估完成后手动收口。

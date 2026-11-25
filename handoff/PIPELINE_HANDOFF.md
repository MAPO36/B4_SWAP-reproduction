# T10 pipeline 交接 / 恢复说明

- 更新时间：2026-11-25 14:41
- 当前工作人员：承
- Pipeline PID：`/tmp/pipeline_to_t10.pid`（17338）
- 状态源：`workSpace/runs/pipeline_to_t10_status.json`
- Heartbeat（每 5 分钟）：`workSpace/runs/pipeline_heartbeat.json`，PID 35159
- 总日志：`workSpace/runs/pipeline_to_t10.log`

## 当前阶段

- T8b 1k：PASS（7/7，VRAM 17660 MiB，`model_1000.pt`）
- T8c 5/100-iter + 6 视频：PASS
- **R2 10k：运行中**（PID 31107，`R2_10k_20261124-215219.log`，当前 6779/10000，ETA 约 5.2 h）
- 后续：R2 18 格 → R3 10k → R3 18 格 → T10

## 如果 pipeline 进程挂了

`run_to_t10.py` 已改成可恢复/幂等：

```bash
cd ~/B4_2025/SWAP
source ~/miniconda3/etc/profile.d/conda.sh && conda activate wmp
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
nohup python workSpace/tools/t10/run_to_t10.py   > workSpace/runs/pipeline_to_t10.log 2>&1 &
echo $! > /tmp/pipeline_to_t10.pid
```

恢复逻辑：
- 1k / R3 5 / R3 100 已有 PASS JSON → 跳过；
- R2/R3 10k：PID 还活着就等待；`model_10000.pt` 已存在则只做验收，不重训；
- R2/R3 18 格：`eval_*_summary/overall.csv` 已存在则跳过；
- T10：表已无 pending 则跳过生成，并调用 `finalize_t10.py` 写最终报告。

## 停止

```bash
kill $(cat /tmp/pipeline_to_t10.pid)   # 停编排
kill $(cat /tmp/R2_10k.pid)            # 停当前 R2 10k
kill $(cat /tmp/R3_10k.pid)            # 如 R3 10k 在跑
```

## 监控

```bash
cat workSpace/runs/pipeline_to_t10_status.json
tail -f workSpace/runs/pipeline_to_t10.log
tail -f workSpace/runs/R2/logs/R2_10k_*.log
```

定时检查：09:00（R2 10k 进度）、16:00（R2 10k 完成/评估）。

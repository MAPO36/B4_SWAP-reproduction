#!/bin/bash
# Point the on-screen terminal + txt reminder at the R1 10k run.
set -uo pipefail
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
LOG=$RUN/logs
export DISPLAY=:1
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

echo "=== update txt reminder ==="
cat > "$RUN/训练中请勿关机.txt" <<'TXT'
========================================
  训练正在进行中，请勿关机 / 重启 / 断电！
========================================

当前任务：SWAP-lite 阶段 4（R1 SymLoss 10k 训练）
预计完成：2026-11-19 约 15:00
日志：/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR/logs/r1_10k.log

关机会中断约 17 小时的训练进度。
如确实需要关机，请先确认训练已经结束。
TXT
ls -la "$RUN/训练中请勿关机.txt"

echo "=== relaunch on-screen terminal (r1_10k) ==="
pkill -f 'gnome-terminal-server' 2>/dev/null || true
sleep 2
nohup gnome-terminal --maximize --title="TRAINING IN PROGRESS - DO NOT SHUT DOWN" -- bash -c '
while :; do
  clear
  echo "=============================================================="
  echo "      TRAINING IN PROGRESS - DO NOT SHUT DOWN / POWER OFF"
  echo "  训练进行中，请勿关机 / 重启 / 断电"
  echo "=============================================================="
  if pgrep -f "task=go2_amp_lhr_r1" >/dev/null 2>&1; then
    echo "PHASE: R1 SymLoss 10k (stage 4)  -  log: logs/r1_10k.log"
    tail -n 45 /home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR/logs/r1_10k.log
  else
    echo "PHASE: no training process running"
    tail -n 30 /home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR/logs/r1_10k.log 2>/dev/null
  fi
  echo
  echo "--------------------------------------------------------------"
  echo "GPU:"; nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader
  echo "time: $(date "+%F %T")   refresh: 10 s   (closing this window does not stop training)"
  sleep 10
done
' > /tmp/train_terminal.log 2>&1 &
sleep 3
xwininfo -root -tree 2>/dev/null | grep -iE 'TRAINING IN PROGRESS' | head -2 || echo "terminal window not found"

echo "=== comparison numbers ==="
echo "--- R0 1k smoke (old run, 11-17) ---"
grep -a 'Mean reward:' "$LOG/smoke.log" 2>/dev/null | tail -1
grep -a 'Mean episode terrain_level:' "$LOG/smoke.log" 2>/dev/null | tail -1
echo "--- R1 1k smoke (today) ---"
grep -a 'Mean reward:' "$LOG/r1_smoke.log" 2>/dev/null | tail -1
grep -a 'Mean episode terrain_level:' "$LOG/r1_smoke.log" 2>/dev/null | tail -1
echo "--- R1 10k progress ---"
grep -a 'Learning iteration' "$LOG/r1_10k.log" 2>/dev/null | tail -2

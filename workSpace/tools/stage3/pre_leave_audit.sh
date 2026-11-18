#!/bin/bash
# Pre-leave audit: deliverables, logs, detached-process safety, power/suspend settings.
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
echo "=== now / uptime ==="; date '+%F %T'; uptime
echo "=== git ==="; cd "$SWAP" && git log --oneline -5 && echo "--- status ---" && git status --short
echo "=== logs.md tail ==="; tail -4 handoff/logs.md
echo "=== STATUS head ==="; head -6 handoff/STATUS.md
echo "=== deliverable files ==="
for f in \
  wmp_overlay/files/legged_gym/utils/lhr_terrain.py \
  wmp_overlay/files/legged_gym/envs/go2/go2_amp_lhr_config.py \
  wmp_overlay/files/legged_gym/envs/go2/go2_amp_lhr_r1_config.py \
  wmp_overlay/files/train_lhr.py \
  wmp_overlay/files/rsl_rl/utils/symmetry.py \
  wmp_overlay/files/rsl_rl/algorithms/amp_ppo.py \
  wmp_overlay/files/rsl_rl/runners/wmp_runner.py \
  wmp_overlay/files/legged_gym/scripts/eval_lhr.py \
  wmp_overlay/files/legged_gym/envs/__init__.py \
  workSpace/tools/stage3/run_lhr_eval_matrix.sh \
  workSpace/tools/stage3/aggregate_lhr.py \
  workSpace/tools/stage3/make_lhr_figures.py \
  workSpace/tools/stage3/test_symloss.py \
  workSpace/tools/stage3/resume_r0_lhr.sh \
  workSpace/tools/stage3/run_r1_smoke.sh \
  workSpace/tools/stage3/post_resume_pipeline.sh ; do
  [ -f "$f" ] && echo "OK   $f" || echo "MISS $f"
done
echo "=== processes & parent/tty (critical: tty must be ?) ==="
ps -eo pid,ppid,tty,etime,args | grep -E 'resume_r0_lhr|train_lhr|post_resume_pipeline' | grep -v grep
echo "=== who ==="; who
echo "=== GDM/login sessions ==="; loginctl list-sessions 2>/dev/null | head -8
echo "=== power settings (suspend risk) ==="
gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-type 2>/dev/null || echo "gsettings unavailable"
gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-ac-timeout 2>/dev/null
gsettings get org.gnome.settings-daemon.plugins.power sleep-inactive-battery-type 2>/dev/null
systemctl is-active sleep.target suspend.target hibernate.target 2>/dev/null
echo "=== training progress ==="
grep -a 'Learning iteration' "$RUN/logs/resume9000.log" | tail -1
grep -a 'Mean reward:' "$RUN/logs/resume9000.log" | tail -1
echo "=== pipeline log tail ==="; tail -4 "$RUN/logs/post_resume.log" 2>/dev/null
echo "=== seed0 ==="; ls -la "$RUN/seed0/" 2>/dev/null
echo "=== /tmp launcher copies ==="
ls -la /tmp/resume_r0_lhr.sh /tmp/post_resume_pipeline.sh /tmp/run_r1_smoke.sh 2>/dev/null

#!/usr/bin/env python3
"""Sequential pipeline from the T8b 1k smoke to T10.

Order (single GPU, no concurrency):
  1. wait for the running R2 1k smoke, validate it;
  2. R3 5-iter preflight, then R3 100-iter smoke + one video;
  3. R2 10k, validate; R2 18-cell LHR/RHL eval + 6 videos;
  4. R3 10k, validate; R3 18-cell LHR/RHL eval + 6 videos;
  5. T10 four-group table + mirror-gap figure.

Every long training has its own CONFIRM=YES gate; this orchestrator is the
explicit confirmation for the user's "继续进行开发到T10结束" instruction.
If any gate fails the pipeline stops and leaves the logs/status in place.

Run detached:
  nohup python3 workSpace/tools/t10/run_to_t10.py \
      > workSpace/runs/pipeline_to_t10.log 2>&1 &
  echo $! > /tmp/pipeline_to_t10.pid
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STATUS = ROOT / "workSpace/runs/pipeline_to_t10_status.json"
STATUS.parent.mkdir(parents=True, exist_ok=True)


def log(msg):
    print("[pipeline %s] %s" % (time.strftime("%F %T"), msg), flush=True)


def write_status(stage, detail=""):
    STATUS.write_text(json.dumps({
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "stage": stage,
        "detail": detail,
    }, indent=2, ensure_ascii=False) + "\n")


def run(cmd, env=None, check=True, cwd=None):
    log("RUN " + " ".join(str(c) for c in cmd))
    p = subprocess.run(cmd, cwd=str(cwd or ROOT), env=env)
    if check and p.returncode != 0:
        raise RuntimeError("command failed rc=%d: %s" % (p.returncode, cmd))
    return p.returncode


def wait_pid_file(path, label):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError("missing PID file %s for %s" % (path, label))
    pid = int(path.read_text().strip())
    log("waiting for %s pid=%d" % (label, pid))
    while Path("/proc/%d" % pid).exists():
        time.sleep(30)
    log("%s exited" % label)


def kill_pid_file(path):
    path = Path(path)
    if not path.is_file():
        return
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, signal.SIGTERM)
        log("killed monitor pid=%d" % pid)
    except (ProcessLookupError, ValueError, OSError):
        pass


def latest(pattern):
    hits = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not hits:
        raise RuntimeError("no file matching %s" % pattern)
    return hits[-1]


def pass_json(path):
    try:
        return json.loads(Path(path).read_text()).get("status") == "PASS"
    except (OSError, ValueError, AttributeError):
        return False


def pid_alive_file(path):
    try:
        pid = int(Path(path).read_text().strip())
        return Path("/proc/%d" % pid).exists()
    except (OSError, ValueError):
        return False


def gifs_ready(dirpath, n=6):
    return len(list(Path(dirpath).glob("*.gif"))) >= n


def table_ready(path):
    p = Path(path)
    if not p.is_file():
        return False
    text = p.read_text()
    return "pending" not in text


def validate(log_path, vram_path, ckpt_dir, expect, every, out, policy=None):
    cmd = [sys.executable, "workSpace/tools/t8b/validate_smoke.py",
           "--log", str(log_path), "--vram", str(vram_path),
           "--ckpt-dir", str(ckpt_dir), "--expect-iters", str(expect),
           "--checkpoint-every", str(every), "--out", str(out)]
    if policy:
        cmd += ["--expect-policy", policy]
    run(cmd, check=True)
    data = json.loads(Path(out).read_text())
    if data.get("status") != "PASS":
        raise RuntimeError("validation failed: %s" % out)
    log("validation PASS: %s" % out)


def r3_smoke(iters):
    out = ROOT / ("workSpace/runs/T8c/R3_smoke%d_validation.json" % iters)
    if pass_json(out):
        log("R3 %d-iter smoke already PASS; skip" % iters)
        return
    run(["bash", "workSpace/tools/t8c/run_r3_smoke.sh", str(iters)], check=True)
    data = json.loads(out.read_text())
    if data.get("status") != "PASS":
        raise RuntimeError("R3 smoke %d validation failed" % iters)
    log("R3 %d-iter smoke PASS" % iters)


def r3_video():
    gifdir = ROOT / "workSpace/runs/T8c/videos_r3_smoke100"
    if gifs_ready(gifdir):
        log("R3 100-iter videos already 6/6; skip")
        return
    env = os.environ.copy()
    env.update({
        "TASK": "go2_amp_lhr_r3",
        "CONDITION": "R3-smoke100",
        "LOAD_RUN": "R3_smoke100",
        "CKPT_ITER": "100",
        "TAG": "r3_smoke100",
        "RUNROOT": str(ROOT / "workSpace/runs/T8c"),
        "RUN": str(ROOT / "workSpace/runs/T8c"),
    })
    rc = run(["bash", "workSpace/tools/stage3/run_videos_for_condition.sh"],
             env=env, check=False)
    if rc != 0:
        log("WARN: R3 100-iter video failed rc=%d (continuing; T9 does not depend on it)" % rc)


def r2_10k():
    out = ROOT / "workSpace/runs/R2/R2_10k_validation.json"
    ckpt = ROOT / "WMP/logs/go2_lhr_example/R2/model_10000.pt"
    if pass_json(out) and ckpt.is_file():
        log("R2 10k already PASS; skip")
        return
    if pid_alive_file("/tmp/R2_10k.pid"):
        log("R2 10k already running; wait")
        wait_pid_file("/tmp/R2_10k.pid", "R2 10k")
        kill_pid_file("/tmp/R2_vram_monitor.pid")
    elif not ckpt.is_file():
        env = os.environ.copy()
        env["CONFIRM"] = "YES"
        run(["bash", "workSpace/tools/t8b/run_r2_10k.sh"], env=env, check=True)
        wait_pid_file("/tmp/R2_10k.pid", "R2 10k")
        kill_pid_file("/tmp/R2_vram_monitor.pid")
    else:
        log("R2 10k checkpoint exists; validate only")
    log_path = latest("workSpace/runs/R2/logs/R2_10k_*.log")
    vram_path = latest("workSpace/runs/R2/logs/vram_R2_10k_*.csv")
    validate(log_path, vram_path, "WMP/logs/go2_lhr_example/R2", 10000, 500, out)


def r2_eval():
    summary = ROOT / "workSpace/runs/R2/eval_r2_summary/overall.csv"
    if summary.is_file():
        log("R2 eval summary exists; skip")
        return
    run(["bash", "workSpace/tools/t8b/run_r2_eval.sh"], check=True)
    if not summary.is_file():
        raise RuntimeError("R2 eval summary missing")


def r3_10k():
    out = ROOT / "workSpace/runs/R3/R3_10k_validation.json"
    ckpt = ROOT / "WMP/logs/go2_lhr_example/R3/model_10000.pt"
    if pass_json(out) and ckpt.is_file():
        log("R3 10k already PASS; skip")
        return
    if pid_alive_file("/tmp/R3_10k.pid"):
        log("R3 10k already running; wait")
        wait_pid_file("/tmp/R3_10k.pid", "R3 10k")
        kill_pid_file("/tmp/R3_vram_monitor.pid")
    elif not ckpt.is_file():
        env = os.environ.copy()
        env["CONFIRM"] = "YES"
        run(["bash", "workSpace/tools/t9/run_r3_10k.sh"], env=env, check=True)
        wait_pid_file("/tmp/R3_10k.pid", "R3 10k")
        kill_pid_file("/tmp/R3_vram_monitor.pid")
    else:
        log("R3 10k checkpoint exists; validate only")
    log_path = latest("workSpace/runs/R3/logs/R3_10k_*.log")
    vram_path = latest("workSpace/runs/R3/logs/vram_R3_10k_*.csv")
    validate(log_path, vram_path, "WMP/logs/go2_lhr_example/R3", 10000, 500, out,
             policy="ActorCriticWMPSE")


def r3_eval():
    summary = ROOT / "workSpace/runs/R3/eval_r3_summary/overall.csv"
    if summary.is_file():
        log("R3 eval summary exists; skip")
        return
    run(["bash", "workSpace/tools/t9/run_r3_eval.sh"], check=True)
    if not summary.is_file():
        raise RuntimeError("R3 eval summary missing")


def t10():
    out = ROOT / "workSpace/runs/T10"
    table = out / "four_group_table.csv"
    if not table_ready(table):
        run([sys.executable, "workSpace/tools/t10/make_four_group_table.py",
             "--run", "R0=workSpace/runs/R0_LHR",
             "--run", "R1=workSpace/runs/R1",
             "--run", "R2=workSpace/runs/R2",
             "--run", "R3=workSpace/runs/R3",
             "--out", str(out)], check=True)
    else:
        log("T10 table already has no pending; skip generation")
    if not table.is_file():
        raise RuntimeError("T10 table missing")
    if "pending" in table.read_text():
        raise RuntimeError("T10 table still has pending R2/R3")
    dst = ROOT / "Materials/SWAP-lite/T10"
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("four_group_table.csv", "four_group_table.md",
                 "four_group_by_family.csv",
                 "four_group_lhr_rhl.png", "four_group_mirror_gap.png"):
        if (out / name).is_file():
            shutil.copy2(out / name, dst / name)
    draft = dst / "T10_report_draft.md"
    if draft.is_file():
        run([sys.executable, "workSpace/tools/t10/finalize_t10.py",
             "--table", str(table), "--draft", str(draft),
             "--out", str(dst / "T10_report.md")], check=True)
    log("T10 materials -> %s" % dst)


def main():
    if os.environ.get("DRY_RUN") == "1":
        log("DRY_RUN: 1k -> R3 5 -> R3 100 -> R3 video -> R2 10k -> R2 eval -> R3 10k -> R3 eval -> T10")
        return 0

    out1k = ROOT / "workSpace/runs/T8b/R2_1k_validation_pipeline.json"
    if pass_json(out1k):
        log("R2 1k already PASS; skip")
    else:
        write_status("waiting_1k", "waiting for R2 1k pid")
        if pid_alive_file("/tmp/R2_smoke_1k.pid"):
            wait_pid_file("/tmp/R2_smoke_1k.pid", "R2 1k")
        log_path = latest("workSpace/runs/T8b/logs/R2_smoke_1k_*.log")
        vram_path = latest("workSpace/runs/T8b/logs/vram_R2_smoke_1k_*.csv")
        validate(log_path, vram_path, "WMP/logs/go2_lhr_example/R2_smoke_1k", 1000, 250,
                 out1k)

    write_status("r3_5", "R3 5-iter preflight")
    r3_smoke(5)

    write_status("r3_100", "R3 100-iter smoke")
    r3_smoke(100)
    r3_video()

    write_status("r2_10k", "R2 10k")
    r2_10k()
    write_status("r2_eval", "R2 18-cell eval + videos")
    r2_eval()

    write_status("r3_10k", "R3 10k")
    r3_10k()
    write_status("r3_eval", "R3 18-cell eval + videos")
    r3_eval()

    write_status("t10", "four-group table + gap figure")
    t10()
    write_status("done", "T10 complete")
    log("PIPELINE DONE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        write_status("failed", str(exc))
        log("PIPELINE FAILED: %r" % (exc,))
        raise

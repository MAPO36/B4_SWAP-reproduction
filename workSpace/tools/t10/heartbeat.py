#!/usr/bin/env python3
"""Write a lightweight heartbeat for the long T10 pipeline.

    nohup python workSpace/tools/t10/heartbeat.py \
      > workSpace/runs/heartbeat.log 2>&1 &
    echo $! > /tmp/pipeline_heartbeat.pid

Writes workSpace/runs/pipeline_heartbeat.json every 5 minutes.  Read-only for
the GPU (nvidia-smi query only); it never starts/stops training.
"""
import argparse
import glob
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "workSpace/runs/pipeline_heartbeat.json"
STATUS = ROOT / "workSpace/runs/pipeline_to_t10_status.json"


def latest(pattern):
    hits = sorted(ROOT.glob(pattern), key=lambda p: p.stat().st_mtime)
    return hits[-1] if hits else None


def parse_log(path, label):
    if path is None:
        return None
    text = Path(path).read_text(errors="replace")
    import re
    it = re.findall(r"Learning iteration\s+(\d+)/", text)
    rew = re.findall(r"Mean reward:\s*([-+0-9.eE]+)", text)
    lvl = re.findall(r"Mean episode terrain_level:\s*([-+0-9.eE]+)", text)
    eta = re.findall(r"ETA:\s*([0-9.]+)s", text)
    return {
        "log": str(path),
        "iter": int(it[-1]) if it else None,
        "reward": float(rew[-1]) if rew else None,
        "terrain_level": float(lvl[-1]) if lvl else None,
        "eta_s": float(eta[-1]) if eta else None,
    }


def gpu():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
        mem, total, util, temp = [x.strip() for x in out.split(",")]
        return {"memory_used_mib": float(mem), "memory_total_mib": float(total),
                "util_pct": float(util), "temp_c": float(temp)}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=300)
    args = ap.parse_args()
    while True:
        stage = None
        try:
            stage = json.loads(STATUS.read_text())
        except (OSError, ValueError):
            pass
        hb = {
            "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stage": stage,
            "r2_10k": parse_log(latest("workSpace/runs/R2/logs/R2_10k_*.log"), "R2"),
            "r3_10k": parse_log(latest("workSpace/runs/R3/logs/R3_10k_*.log"), "R3"),
            "gpu": gpu(),
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(hb, indent=2, ensure_ascii=False) + "\n")
        print("[heartbeat] %s %s" % (hb["updated"], hb["stage"].get("stage") if hb["stage"] else "?"), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

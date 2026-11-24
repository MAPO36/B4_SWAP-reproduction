#!/usr/bin/env python3
"""Validate a T8b R2 1k smoke run against the four acceptance checks.

Run from the SWAP root:

    python workSpace/tools/t8b/validate_smoke.py \
        --log workSpace/runs/T8b/logs/R2_smoke_1k_*.log \
        --vram workSpace/runs/T8b/logs/vram_R2_smoke_1k_*.csv \
        --ckpt-dir WMP/logs/go2_lhr_example/R2_smoke_1k \
        --expect-iters 1000 --out workSpace/runs/T8b/smoke_validation.json

Checks (the four items in STATUS §四):
  1. both switches are on in the startup line;
  2. no NaN / Traceback / RuntimeError;
  3. reward does not collapse (final reward > 0 and finite);
  4. VRAM peak <= 24 GB (24564 MiB on the 4090).
Plus: the final checkpoint exists and the run printed its PASS line.
"""
import argparse
import csv
import glob
import json
import math
import re
import sys
from pathlib import Path


def read_text(path):
    return Path(path).read_text(errors="replace")


def parse_vram(path):
    peak = 0.0
    n = 0
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                used = float(row[1].strip().split()[0])
            except (ValueError, IndexError):
                continue
            peak = max(peak, used)
            n += 1
    return peak, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--vram", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--expect-iters", type=int, default=1000)
    ap.add_argument("--checkpoint-every", type=int, default=250)
    ap.add_argument("--expect-policy", default=None,
                    help="e.g. ActorCriticWMPSE for R3; checks the WMPRunner line")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()

    text = read_text(args.log)
    checks = []

    def add(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    sw = re.search(r"equiv_encdec=(\w+)\s+equiv_rssm=(\w+)", text)
    add("switches_on", bool(sw and sw.group(1) == "True" and sw.group(2) == "True"),
        sw.group(0) if sw else "switch line not found")

    if args.expect_policy:
        pm = re.search(r"\[WMPRunner\] policy=(\w+)\s+equiv_policy=(\w+)", text)
        ok = bool(pm and pm.group(1) == args.expect_policy and pm.group(2) == "True")
        add("policy_class", ok, pm.group(0) if pm else "policy line not found")

    bad = re.findall(r"NaN|Traceback|RuntimeError|CUDA out of memory", text)
    add("no_nan_or_error", not bad, "matches=%s" % (bad[:5],))

    its = [int(m.group(1)) for m in re.finditer(r"Learning iteration\s+(\d+)/(\d+)", text)]
    rewards = [float(m.group(1)) for m in re.finditer(r"Mean reward:\s*([-+0-9.eE]+)", text)]
    finite_rewards = [r for r in rewards if math.isfinite(r)]
    final_reward = finite_rewards[-1] if finite_rewards else float("nan")
    real_complete = bool(its) and max(its) >= args.expect_iters - 1
    complete = real_complete or args.allow_incomplete
    add("completed_iters", complete,
        "seen=%d max=%s expect=%d" % (len(its), max(its) if its else None, args.expect_iters))
    add("reward_finite_positive",
        bool(finite_rewards) and final_reward > 0.0,
        "final=%.4f min=%.4f max=%.4f n=%d" % (
            final_reward, min(finite_rewards or [0]), max(finite_rewards or [0]),
            len(finite_rewards)))

    peak, n_vram = parse_vram(args.vram)
    add("vram_peak_le_24gb", peak <= 24564.0 and n_vram > 0,
        "peak=%.0f MiB samples=%d" % (peak, n_vram))

    pass_line = re.search(r"PASS:\s*(\d+)\s+iterations completed", text)
    add("pass_line", bool(pass_line),
        pass_line.group(0) if pass_line else "PASS line not found")

    ckpt_dir = Path(args.ckpt_dir)
    ckpts = sorted(p.name for p in ckpt_dir.glob("model_*.pt")) if ckpt_dir.is_dir() else []
    every = max(1, args.checkpoint_every)
    want = ["model_%d.pt" % (i * every) for i in range(1, args.expect_iters // every + 1)]
    missing = [w for w in want if w not in ckpts] if real_complete else []
    add("checkpoints", not missing, "files=%s missing=%s" % (ckpts, missing))

    failed = [c for c in checks if not c["ok"]]
    result = {
        "run": Path(args.log).stem,
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "final_reward": final_reward,
        "vram_peak_mib": peak,
        "iterations_seen": len(its),
        "checkpoints": ckpts,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

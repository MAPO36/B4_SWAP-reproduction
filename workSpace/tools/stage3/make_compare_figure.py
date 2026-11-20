#!/usr/bin/env python
"""Comparison figures for T6: R0-LHR vs R1 (SymLoss), 18 cells LHR/RHL + symmetric error."""
import argparse
import csv
import json
import os

import numpy as np


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR")
    args = ap.parse_args()
    run = args.run_dir
    rows = read_csv(os.path.join(run, "compare_R0_R1.csv"))
    data = json.load(open(os.path.join(run, "compare_R0_R1.json"), encoding="utf-8"))
    out = os.path.join(run, "figures_compare")
    os.makedirs(out, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = ["box", "stair", "gap"]
    levels = [1, 2, 3]
    colors = {"r0": "#4C78A8", "r1": "#E45756"}
    labels = ["%s/L%d" % (r["family"], int(r["level"])) for r in rows]
    x = np.arange(len(rows))
    w = 0.2

    # 1) success rates: 4 bars per cell (R0 LHR/RHL, R1 LHR/RHL)
    fig, ax = plt.subplots(figsize=(16, 5.5))
    ax.bar(x - 1.5 * w, [fnum(r["r0_lhr_pct"]) or 0 for r in rows], w, label="R0 LHR", color="#4C78A8")
    ax.bar(x - 0.5 * w, [fnum(r["r0_rhl_pct"]) or 0 for r in rows], w, label="R0 RHL", color="#9ecae1")
    ax.bar(x + 0.5 * w, [fnum(r["r1_lhr_pct"]) or 0 for r in rows], w, label="R1 LHR", color="#E45756")
    ax.bar(x + 1.5 * w, [fnum(r["r1_rhl_pct"]) or 0 for r in rows], w, label="R1 RHL", color="#ffb3b3")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("success rate [%] (200 trials/cell)")
    ax.set_title("T6: R0-LHR vs R1 (SymLoss) — LHR (in-distribution) vs RHL (mirror)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_compare_success.png"), dpi=110)
    plt.close(fig)

    # 2) mirror gap comparison
    fig, ax = plt.subplots(figsize=(13, 5))
    g0 = [fnum(r["r0_gap_pp"]) or 0 for r in rows]
    g1 = [fnum(r["r1_gap_pp"]) or 0 for r in rows]
    ax.bar(x - w / 2, g0, w, label="R0-LHR gap", color="#4C78A8")
    ax.bar(x + w / 2, g1, w, label="R1 gap", color="#E45756")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("mirror gap = LHR - RHL [pp]")
    ax.set_title("T6: mirror gap per cell (positive = mirrored terrain worse)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_compare_mirror_gap.png"), dpi=110)
    plt.close(fig)

    # 3) symmetric error comparison
    fig, ax = plt.subplots(figsize=(13, 5.4))
    s0 = [fnum(r["r0_sym_err"]) or 0 for r in rows]
    s1 = [fnum(r["r1_sym_err"]) or 0 for r in rows]
    b0 = ax.bar(x - w / 2, s0, w, label="R0-LHR", color="#4C78A8")
    b1 = ax.bar(x + w / 2, s1, w, label="R1 SymLoss", color="#E45756")
    for bars in (b0, b1):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.04, "%.2f" % h,
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("mean symmetric error\n||mu(F(o),h) - F_a(mu(o,h))||  (lower is better)")
    ax.set_title("T6: symmetric error of the actor on mirrored observations (h fixed / not mirrored)\n"
                 "This is an action-space local consistency metric, NOT the success-rate mirror gap")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_compare_sym_error.png"), dpi=110)
    plt.close(fig)

    print("[figures] saved to", out, sorted(os.listdir(out)))


if __name__ == "__main__":
    main()

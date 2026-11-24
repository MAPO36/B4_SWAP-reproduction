#!/usr/bin/env python3
"""T10: four-group ablation table + mirror-gap figure.

Reads the per-condition `overall.csv` / `lhr_rhl_pairs.csv` produced by
`aggregate_lhr.py`, and writes a combined LHR/RHL table.  LHR and RHL are
**never averaged**; the mirror gap is reported separately.

Missing conditions (e.g. R2/R3 before training) are written as `pending`,
never as 0.

Example:
  python workSpace/tools/t10/make_four_group_table.py \
    --run R0=workSpace/runs/R0_LHR \
    --run R1=workSpace/runs/R1 \
    --run R2=workSpace/runs/R2 \
    --run R3=workSpace/runs/R3 \
    --out workSpace/runs/T10
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_file(root, name):
    root = Path(root)
    direct = root / name
    if direct.is_file():
        return direct
    hits = sorted(root.glob("eval_*_summary/" + name))
    return hits[-1] if hits else None


def load_overall(root):
    p = find_file(root, "overall.csv")
    if not p:
        return None
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    r = rows[0]
    out = {"source": str(p)}
    for k in ("n_pairs", "lhr_mean_pct", "rhl_mean_pct",
              "mirror_gap_mean_pp", "mirror_gap_abs_mean_pp"):
        try:
            out[k] = float(r[k])
        except (KeyError, TypeError, ValueError):
            out[k] = float("nan")
    return out


def load_pairs(root):
    p = find_file(root, "lhr_rhl_pairs.csv")
    if not p:
        return None, []
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    return p, rows


def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "pending"
    return ("%." + str(nd) + "f") % v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[], metavar="LABEL=PATH",
                    help="repeat for R0/R1/R2/R3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.run:
        ap.error("at least one --run LABEL=PATH is required")

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    runs = []
    for spec in args.run:
        if "=" not in spec:
            ap.error("--run must be LABEL=PATH, got %r" % spec)
        label, path = spec.split("=", 1)
        overall = load_overall(path)
        pairs_path, pairs = load_pairs(path)
        runs.append({"label": label, "path": path, "overall": overall,
                     "pairs_path": pairs_path, "pairs": pairs})

    # ---- combined table -------------------------------------------------- #
    table = []
    for r in runs:
        o = r["overall"]
        if o is None:
            table.append({"condition": r["label"], "n_pairs": "pending",
                          "lhr_pct": "pending", "rhl_pct": "pending",
                          "gap_pp": "pending", "abs_gap_pp": "pending",
                          "status": "pending (no overall.csv)"})
        else:
            table.append({
                "condition": r["label"],
                "n_pairs": int(o["n_pairs"]) if math.isfinite(o["n_pairs"]) else "?",
                "lhr_pct": fmt(o["lhr_mean_pct"]),
                "rhl_pct": fmt(o["rhl_mean_pct"]),
                "gap_pp": fmt(o["mirror_gap_mean_pp"]),
                "abs_gap_pp": fmt(o["mirror_gap_abs_mean_pp"]),
                "status": "done",
            })

    csv_path = outdir / "four_group_table.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "n_pairs", "lhr_pct",
                                          "rhl_pct", "gap_pp", "abs_gap_pp", "status"])
        w.writeheader()
        w.writerows(table)

    md = ["# 四组消融汇总（LHR / RHL 分列，不平均）", "",
          "> `gap = LHR - RHL`（百分点）。`pending` 表示该组尚未训练/评估，**不是 0**。",
          "> 每组 200 trials/格，18 格；LHR/RHL 不得合并成一个数。", "",
          "| 条件 | 配对数 | LHR 成功率 (%) | RHL 成功率 (%) | gap (pp) | \\|gap\\| (pp) | 状态 |",
          "|---|---:|---:|---:|---:|---:|---|"]
    for row in table:
        md.append("| {condition} | {n_pairs} | {lhr_pct} | {rhl_pct} | {gap_pp} | {abs_gap_pp} | {status} |".format(**row))
    md_path = outdir / "four_group_table.md"
    md_path.write_text("\n".join(md) + "\n")

    # ---- per-family table (only for conditions with pairs) -------------- #
    fam_rows = []
    for r in runs:
        if not r["pairs"]:
            fam_rows.append({"condition": r["label"], "box_lhr": "pending", "box_rhl": "pending",
                             "stair_lhr": "pending", "stair_rhl": "pending",
                             "gap_lhr": "pending", "gap_rhl": "pending"})
            continue
        row = {"condition": r["label"]}
        for fam in ("box", "stair", "gap"):
            vals = [p for p in r["pairs"] if p.get("family") == fam]
            lhr = [float(p["lhr_pct"]) for p in vals if p.get("lhr_pct") not in (None, "")]
            rhl = [float(p["rhl_pct"]) for p in vals if p.get("rhl_pct") not in (None, "")]
            row[fam + "_lhr"] = fmt(sum(lhr) / len(lhr)) if lhr else "pending"
            row[fam + "_rhl"] = fmt(sum(rhl) / len(rhl)) if rhl else "pending"
        fam_rows.append(row)

    fam_csv = outdir / "four_group_by_family.csv"
    with open(fam_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "box_lhr", "box_rhl",
                                          "stair_lhr", "stair_rhl",
                                          "gap_lhr", "gap_rhl"])
        w.writeheader()
        w.writerows(fam_rows)

    # ---- figure: LHR vs RHL, plus gap ----------------------------------- #
    labels = [r["label"] for r in runs]
    lhr = [r["overall"]["lhr_mean_pct"] if r["overall"] else float("nan") for r in runs]
    rhl = [r["overall"]["rhl_mean_pct"] if r["overall"] else float("nan") for r in runs]
    gap = [r["overall"]["mirror_gap_mean_pp"] if r["overall"] else float("nan") for r in runs]
    x = list(range(len(labels)))
    w = 0.36

    fig, ax = plt.subplots(figsize=(max(6, 2.0 * len(labels)), 4.2))
    b1 = ax.bar([i - w / 2 for i in x], lhr, w, label="LHR (in-distribution)", color="#2b6cb0")
    b2 = ax.bar([i + w / 2 for i in x], rhl, w, label="RHL (mirrored)", color="#dd6b20")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            if math.isfinite(h):
                ax.text(rect.get_x() + rect.get_width() / 2, h + 1, "%.1f" % h,
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("success rate (%)")
    ax.set_title("SWAP-lite four groups: LHR vs RHL (200 trials/cell)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "four_group_lhr_rhl.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(max(6, 2.0 * len(labels)), 3.8))
    bars = ax.bar(labels, gap, color="#4a5568")
    for rect in bars:
        h = rect.get_height()
        if math.isfinite(h):
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.5, "%.2f pp" % h,
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("LHR - RHL (pp)")
    ax.set_title("Mirror gap (lower is better)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "four_group_mirror_gap.png", dpi=160)
    plt.close(fig)

    print("[t10] wrote %s" % csv_path)
    print("[t10] wrote %s" % md_path)
    print("[t10] wrote %s" % fam_csv)
    print("[t10] wrote %s/four_group_lhr_rhl.png" % outdir)
    print("[t10] wrote %s/four_group_mirror_gap.png" % outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())

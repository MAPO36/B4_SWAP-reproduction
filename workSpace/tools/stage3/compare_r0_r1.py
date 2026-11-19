#!/usr/bin/env python
"""Compare R0-LHR vs R1 (SymLoss) 18-cell LHR/RHL evaluations (T3 + T6 evidence).

Inputs (produced by run_eval_cells_only.sh):
  <run>/eval_r0_lhr_summary/{metrics.csv,lhr_rhl_pairs.csv,checks.json}
  <run>/eval_r1_summary/{...}

Outputs:
  <run>/compare_R0_R1.md   human-readable comparison + T6 acceptance check
  <run>/compare_R0_R1.csv  per family/level table
  <run>/compare_R0_R1.json full numbers
"""
import csv
import json
import os

FAMILIES = ["box", "stair", "gap"]
LEVELS = [1, 2, 3]


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load(tag_root):
    metrics = read_csv(os.path.join(tag_root, "metrics.csv"))
    pairs = read_csv(os.path.join(tag_root, "lhr_rhl_pairs.csv"))
    checks = json.load(open(os.path.join(tag_root, "checks.json"), encoding="utf-8"))
    return metrics, pairs, checks


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="/home/ubuntu/B4_2025/SWAP/workSpace/runs/R0_LHR")
    args = ap.parse_args()
    run = args.run_dir
    r0_dir = os.path.join(run, "eval_r0_lhr_summary")
    r1_dir = os.path.join(run, "eval_r1_summary")
    r0m, r0p, r0c = load(r0_dir)
    r1m, r1p, r1c = load(r1_dir)

    def key(row):
        return (row["family"], int(row["level"]), row["direction"])

    m0 = {key(r): r for r in r0m}
    m1 = {key(r): r for r in r1m}
    p0 = {(r["family"], int(r["level"])): r for r in r0p}
    p1 = {(r["family"], int(r["level"])): r for r in r1p}

    rows = []
    for fam in FAMILIES:
        for lv in LEVELS:
            a = p0.get((fam, lv), {})
            b = p1.get((fam, lv), {})
            sym0 = [fnum(m0[(fam, lv, d)].get("mean_sym_error")) for d in ("LHR", "RHL")
                    if (fam, lv, d) in m0]
            sym1 = [fnum(m1[(fam, lv, d)].get("mean_sym_error")) for d in ("LHR", "RHL")
                    if (fam, lv, d) in m1]
            sym0 = [x for x in sym0 if x is not None]
            sym1 = [x for x in sym1 if x is not None]
            rows.append({
                "family": fam, "level": lv,
                "r0_lhr_pct": a.get("lhr_pct"), "r0_rhl_pct": a.get("rhl_pct"),
                "r0_gap_pp": a.get("mirror_gap_pp"),
                "r1_lhr_pct": b.get("lhr_pct"), "r1_rhl_pct": b.get("rhl_pct"),
                "r1_gap_pp": b.get("mirror_gap_pp"),
                "gap_change_pp": (fnum(b.get("mirror_gap_pp")) - fnum(a.get("mirror_gap_pp")))
                if a.get("mirror_gap_pp") and b.get("mirror_gap_pp") else None,
                "r0_sym_err": round(sum(sym0) / len(sym0), 4) if sym0 else None,
                "r1_sym_err": round(sum(sym1) / len(sym1), 4) if sym1 else None,
            })
    with open(os.path.join(run, "compare_R0_R1.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    overall = {
        "r0_lhr_mean_pct": mean([fnum(r.get("r0_lhr_pct")) for r in rows]),
        "r0_rhl_mean_pct": mean([fnum(r.get("r0_rhl_pct")) for r in rows]),
        "r0_gap_mean_pp": mean([fnum(r.get("r0_gap_pp")) for r in rows]),
        "r1_lhr_mean_pct": mean([fnum(r.get("r1_lhr_pct")) for r in rows]),
        "r1_rhl_mean_pct": mean([fnum(r.get("r1_rhl_pct")) for r in rows]),
        "r1_gap_mean_pp": mean([fnum(r.get("r1_gap_pp")) for r in rows]),
        "r0_sym_err_mean": mean([r.get("r0_sym_err") for r in rows]),
        "r1_sym_err_mean": mean([r.get("r1_sym_err") for r in rows]),
        "r0_checks_pass": bool(r0c.get("pass")),
        "r1_checks_pass": bool(r1c.get("pass")),
        "r0_cells": len(r0m), "r1_cells": len(r1m),
    }
    t6_ok = (overall["r1_sym_err_mean"] is not None and overall["r0_sym_err_mean"] is not None
             and overall["r1_sym_err_mean"] < overall["r0_sym_err_mean"])
    result = {"overall": overall, "t6_sym_error_reduced": bool(t6_ok), "rows": rows}
    with open(os.path.join(run, "compare_R0_R1.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    def md(rows, cols):
        out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
        for r in rows:
            out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        return "\n".join(out)

    lines = ["# R0-LHR vs R1 (SymLoss): 18-cell LHR/RHL evaluation", "",
             "- run dir: `%s`" % run,
             "- trials: 200 per cell; cells: 3 families x 3 levels x 2 directions",
             "- eval code: `eval_lhr.py` (patched: checkpoint regex + UTF-8 + symmetric-error probing)",
             "",
             "## T6 acceptance (symmetric error, h fixed / not mirrored)",
             "- R0-LHR mean symmetric error: %s" % overall["r0_sym_err_mean"],
             "- R1 mean symmetric error: %s" % overall["r1_sym_err_mean"],
             "- **R1 < R0: %s**" % ("YES" if t6_ok else "NO"),
             "",
             "## Overall success (LHR in-distribution / RHL mirror)",
             "- R0-LHR: LHR %s%% / RHL %s%% / gap %s pp" % (
                 overall["r0_lhr_mean_pct"], overall["r0_rhl_mean_pct"], overall["r0_gap_mean_pp"]),
             "- R1     : LHR %s%% / RHL %s%% / gap %s pp" % (
                 overall["r1_lhr_mean_pct"], overall["r1_rhl_mean_pct"], overall["r1_gap_mean_pp"]),
             "- checks pass: R0=%s R1=%s (cells %d/%d)" % (
                 overall["r0_checks_pass"], overall["r1_checks_pass"],
                 overall["r0_cells"], overall["r1_cells"]),
             "",
             "## Per-cell comparison",
             md(rows, ["family", "level", "r0_lhr_pct", "r0_rhl_pct", "r0_gap_pp",
                       "r1_lhr_pct", "r1_rhl_pct", "r1_gap_pp", "gap_change_pp",
                       "r0_sym_err", "r1_sym_err"]),
             ""]
    with open(os.path.join(run, "compare_R0_R1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("[compare] R0 cells=%d R1 cells=%d" % (len(r0m), len(r1m)))
    print("[compare] sym_err R0=%s R1=%s  T6_reduced=%s" % (
        overall["r0_sym_err_mean"], overall["r1_sym_err_mean"], t6_ok))
    print("[compare] overall:", json.dumps(overall, ensure_ascii=False))


if __name__ == "__main__":
    main()

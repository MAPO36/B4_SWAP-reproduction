#!/usr/bin/env python3
"""Finalize T10: replace the draft table with real numbers and copy figures.

    python workSpace/tools/t10/finalize_t10.py \
      --table workSpace/runs/T10/four_group_table.csv \
      --draft ../Materials/SWAP-lite/T10/T10_report_draft.md \
      --out ../Materials/SWAP-lite/T10/T10_report.md

Refuses if any row is still `pending` unless --allow-pending is given.
"""
import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path


def render_table(rows):
    out = ["## 二、四组表（LHR / RHL 分列）", "",
           "| 条件 | 配对数 | LHR 成功率 (%) | RHL 成功率 (%) | gap (pp) | \\|gap\\| (pp) | 状态 |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        out.append("| {condition} | {n_pairs} | {lhr_pct} | {rhl_pct} | {gap_pp} | {abs_gap_pp} | {status} |".format(**r))
    out += ["", "> gap = LHR − RHL。LHR 与 RHL 不得平均；pending 不是 0。", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figdir", default=None,
                    help="default: directory containing --table")
    ap.add_argument("--allow-pending", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.table, newline="")))
    if not rows:
        raise SystemExit("empty table")
    pending = [r["condition"] for r in rows if "pending" in (r.get("status", "") + r.get("lhr_pct", ""))]
    if pending and not args.allow_pending:
        raise SystemExit("table still has pending rows: %s" % pending)

    draft = Path(args.draft).read_text()
    start = draft.index("## 二、四组表")
    end = draft.index("## 三、图")
    final = draft[:start] + render_table(rows) + "\n" + draft[end:]
    final = final.replace(
        "- 状态：**R0/R1 已完成；R2/R3 训练/评估进行中，表中标 pending**",
        "- 状态：**R0/R1/R2/R3 完成**")
    marker = "## 六、待填"
    if marker in final:
        head = final.split(marker, 1)[0]
        final = (head + "## 六、收口记录\n\n"
                 "- R2/R3 10k 与 18 格评估已完成，表/图由 `make_four_group_table.py` 生成。\n"
                 "- 最终数字见上表；图见本目录。\n\n"
                 "工作署名：承\n")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(final)

    figdir = Path(args.figdir) if args.figdir else Path(args.table).parent
    for name in ("four_group_table.csv", "four_group_table.md",
                 "four_group_by_family.csv",
                 "four_group_lhr_rhl.png", "four_group_mirror_gap.png"):
        src = figdir / name
        if src.is_file():
            shutil.copy2(src, out.parent / name)

    lines = []
    for p in sorted(out.parent.glob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.name))
    (out.parent / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print("[t10] wrote %s" % out)
    print("[t10] copied figures from %s" % figdir)


if __name__ == "__main__":
    sys.exit(main())

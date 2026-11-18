#!/bin/bash
SWAP=/home/ubuntu/B4_2025/SWAP
RUN=$SWAP/workSpace/runs/R0_LHR
OLD=$SWAP/workSpace/runs/s3-20261112-1620-mirror-eval
echo "=== now ==="; date '+%F %T'
echo "=== R1 10k progress ==="
grep -a 'Learning iteration' "$RUN/logs/r1_10k.log" | tail -1
grep -a 'Mean reward:' "$RUN/logs/r1_10k.log" | tail -1
echo "=== GPU now ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader
echo "=== old T3 per-cell cost (s3-20261112 run) ==="
python3 - <<'PY'
import glob, json, os
root = "/home/ubuntu/B4_2025/SWAP/workSpace/runs/s3-20261112-1620-mirror-eval"
files = sorted(glob.glob(os.path.join(root, "*", "summary.json")))
print("cells with summary:", len(files))
rows = []
for p in files[:60]:
    try:
        d = json.load(open(p))
        rows.append((os.path.basename(os.path.dirname(p)), d.get("wall_time_s"), d.get("vram_peak_mib"), d.get("trials_done")))
    except Exception:
        pass
for r in rows[:6]:
    print(r)
ws = [r[1] for r in rows if r[1]]
vs = [r[2] for r in rows if r[2] is not None]
if ws:
    print("wall_time_s: n=%d mean=%.1f min=%.1f max=%.1f  => 18 cells ~ %.1f min" % (
        len(ws), sum(ws)/len(ws), min(ws), max(ws), 18*sum(ws)/len(ws)/60))
if vs:
    print("vram_peak_mib: n=%d mean=%.0f max=%.0f" % (len(vs), sum(vs)/len(vs), max(vs)))
PY
echo "=== old T3 run dirs ==="
ls "$OLD" 2>/dev/null | head -5
echo "=== eval job currently running? ==="
pgrep -af 'eval_lhr|eval_mirror' || echo none

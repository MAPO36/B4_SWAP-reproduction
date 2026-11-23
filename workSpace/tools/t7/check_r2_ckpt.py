"""T7 check: the R2 (Z2) checkpoint and the R0-LHR checkpoint never cross-load.

`WorldModel.save()` writes one file with several state dicts.  The Z2 encoder /
decoder keep the *same tensor shapes* as the vanilla ones but wrap every layer in
an extra module (`..._cnn.layers.0.conv.weight` vs `..._cnn.layers.0.weight`), so
loading an R0-LHR checkpoint into an R2 model (or the reverse) must fail loudly
instead of silently training with mismatched weights.  This script proves that by
comparing the key sets.

    python ../workSpace/tools/t7/check_r2_ckpt.py
"""
import os
import sys

import torch

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
LOGS = os.path.join(WMP_ROOT, "logs", "go2_lhr_example")


def find(name):
    cands = []
    for root, _dirs, files in os.walk(LOGS):
        if name in root and any(f.startswith("model_") and f.endswith(".pt") for f in files):
            cands.append(root)
    if not cands:
        return None
    # prefer the directory whose basename is exactly `name` (R0_LHR, not R0_LHR_smoke)
    exact = [c for c in cands if os.path.basename(c) == name]
    cands = exact or sorted(cands)
    pt = sorted(f for f in os.listdir(cands[-1]) if f.startswith("model_") and f.endswith(".pt"))
    return os.path.join(cands[-1], pt[-1])


def keys(path):
    obj = torch.load(path, map_location="cpu")
    wm = obj.get("world_model_dict", obj.get("world_model", obj))
    return {k: tuple(v.shape) for k, v in wm.items() if hasattr(v, "shape")}


def main():
    r2_path = find("R2_smoke_wm") or find("R2_smoke")
    r0_path = find("R0_LHR")
    print("[ckpt] R2 : %s" % r2_path)
    print("[ckpt] R0 : %s" % r0_path)
    if not r2_path or not r0_path:
        print("[ckpt] SKIP: need both an R2 and an R0-LHR checkpoint")
        return 0

    r2, r0 = keys(r2_path), keys(r0_path)
    only_r2 = sorted(set(r2) - set(r0))
    only_r0 = sorted(set(r0) - set(r2))
    common = sorted(set(r2) & set(r0))
    shape_diff = [k for k in common if r2[k] != r0[k]]
    same = [k for k in common if r2[k] == r0[k]]

    print("[ckpt] world_model entries: R2=%d R0=%d  only_R2=%d only_R0=%d "
          "common(same shape)=%d common(shape differs)=%d"
          % (len(r2), len(r0), len(only_r2), len(only_r0), len(same), len(shape_diff)))
    print("[ckpt] examples only in R2 : %s" % only_r2[:4])
    print("[ckpt] examples only in R0 : %s" % only_r0[:4])
    print("[ckpt] examples common key with different shape: %s"
          % [(k, r2[k], r0[k]) for k in shape_diff[:3]])

    cnn_only_r2 = [k for k in only_r2 if "_cnn" in k]
    cnn_only_r0 = [k for k in only_r0 if "_cnn" in k]
    shared_cnn = [k for k in same if "_cnn" in k]
    # A strict load_state_dict would raise "missing keys / unexpected keys" as soon
    # as one side has keys the other lacks, which is the property we need: no
    # silent cross-load between R0-LHR/R1 and R2 checkpoints.
    ok = bool(only_r2 and only_r0)
    print("[ckpt] depth-CNN conv/linear keys: R2-only=%d R0-only=%d "
          "(shared _cnn keys are the norm affines, %d of them)"
          % (len(cnn_only_r2), len(cnn_only_r0), len(shared_cnn)))
    print("[ckpt] strict load_state_dict would fail in BOTH directions: %s"
          % (ok and "yes" or "no"))
    print("[ckpt] NOTE: load with strict=True only; strict=False would silently "
          "skip the %d R2 depth-CNN weights" % len(cnn_only_r2))
    print("T7 CKPT ISOLATION: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

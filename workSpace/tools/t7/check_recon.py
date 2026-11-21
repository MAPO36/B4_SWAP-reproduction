"""T7 acceptance: reconstruction error of the Z2 depth CNN vs the vanilla one.

Trains two *auto-encoders* with the same budget on real Go2 depth frames
(`dump_depth.py` output):

    vanilla : networks.ConvEncoder  + networks.ConvDecoder   (R0-LHR / R1 path)
    z2      : z2equiv.Z2ConvEncoder + z2equiv.Z2ConvDecoder  (R2 path)

and reports

  * held-out reconstruction MSE / RMSE (the "reconstruction error must not blow
    up" gate of the T7 task card), plus the parameter count of each pair;
  * the mirror consistency of the *trained* pipeline:
        corr = max|dec(enc(F x)) - F dec(enc(x))|          (should be ~0 for z2)
        and  mse(F x) vs mse(x)                            (should be equal for z2)
    which is what "the world model sees a mirrored world the same way" means.

Run from the WMP repo root with the `wmp` env:

    DATA=../workSpace/runs/T7/depth_samples.npy \
      python ../workSpace/tools/t7/check_recon.py
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
DATA = os.environ.get("DATA", os.path.join(WMP_ROOT, "../workSpace/runs/T7/depth_samples.npy"))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(WMP_ROOT, "../workSpace/runs/T7"))
STEPS = int(os.environ.get("STEPS", "800"))
BATCH = int(os.environ.get("BATCH", "64"))
LR = float(os.environ.get("LR", "1e-3"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
VAL_FRACTION = 0.2

sys.path.insert(0, WMP_ROOT)
from dreamer import networks as wnet  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "z2", os.path.join(WMP_ROOT, "dreamer", "z2equiv.py"))
z2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z2)


def build(kind):
    if kind == "vanilla":
        enc = wnet.ConvEncoder((64, 64, 1), depth=32, act="SiLU", norm=True)
        dec = wnet.ConvDecoder(enc.outdim, shape=(1, 64, 64), depth=32, act="SiLU")
    else:
        enc = z2.Z2ConvEncoder((64, 64, 1), depth=32, act="SiLU", norm=True)
        dec = z2.Z2ConvDecoder(enc.outdim, shape=(1, 64, 64), depth=32, act="SiLU")
    return enc.to(DEVICE), dec.to(DEVICE)


def forward(enc, dec, x):
    # (B, H, W, C) -> (B, 1, H, W, C) so the (batch, time, ...) contract holds.
    # clone(): the upstream ConvEncoder used to normalise its input in place.
    return dec(enc(x.clone().unsqueeze(1)))


def evaluate(enc, dec, x, batch=64):
    enc.eval()
    dec.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            xb = x[i:i + batch]
            rec = forward(enc, dec, xb)
            tot += float(F.mse_loss(rec, xb.unsqueeze(1), reduction="sum"))
            n += xb.numel()
    enc.train()
    dec.train()
    return tot / n


def mirror_checks(enc, dec, x):
    enc.eval()
    dec.eval()
    with torch.no_grad():
        rec = forward(enc, dec, x)
        rec_m = forward(enc, dec, z2.mirror_image(x.unsqueeze(1)).squeeze(1))
        commute = float((rec_m - z2.mirror_image(rec)).abs().max())
        mse_x = float(F.mse_loss(rec, x.unsqueeze(1)))
        mse_m = float(F.mse_loss(rec_m, z2.mirror_image(x.unsqueeze(1))))
    return commute, mse_x, mse_m


def run(kind, seed, train, val):
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc, dec = build(kind)
    params = sum(p.numel() for p in enc.parameters()) + sum(p.numel() for p in dec.parameters())
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=LR)
    n = train.shape[0]
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, n, (BATCH,), device=DEVICE)
        xb = train[idx]
        rec = forward(enc, dec, xb)
        loss = F.mse_loss(rec, xb.unsqueeze(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    secs = time.time() - t0
    val_mse = evaluate(enc, dec, val)
    commute, mse_x, mse_m = mirror_checks(enc, dec, val[:128])
    return {
        "kind": kind,
        "seed": seed,
        "params": params,
        "train_seconds": round(secs, 1),
        "val_mse": val_mse,
        "val_rmse": val_mse ** 0.5,
        "mirror_commute_max": commute,
        "val_mse_x": mse_x,
        "val_mse_mirror": mse_m,
    }


def main():
    data = np.load(DATA).astype(np.float32)
    x = torch.from_numpy(data).to(DEVICE)
    g = torch.Generator().manual_seed(1234)
    perm = torch.randperm(x.shape[0], generator=g)
    n_val = int(x.shape[0] * VAL_FRACTION)
    val, train = x[perm[:n_val]], x[perm[n_val:]]
    print("[check_recon] data=%s total=%d train=%d val=%d device=%s steps=%d batch=%d"
          % (DATA, x.shape[0], train.shape[0], val.shape[0], DEVICE, STEPS, BATCH),
          flush=True)

    rows = []
    for kind in ("vanilla", "z2"):
        for seed in SEEDS:
            row = run(kind, seed, train, val)
            rows.append(row)
            print("  %-8s seed=%d params=%d val_mse=%.6f val_rmse=%.6f "
                  "train=%.1fs mirror_commute=%.3e mse_x=%.6f mse_mirror=%.6f"
                  % (row["kind"], row["seed"], row["params"], row["val_mse"],
                     row["val_rmse"], row["train_seconds"], row["mirror_commute_max"],
                     row["val_mse_x"], row["val_mse_mirror"]), flush=True)

    def agg(kind, key):
        vals = [r[key] for r in rows if r["kind"] == kind]
        return float(np.mean(vals))

    baseline_mse = float(val.var())  # MSE of always predicting the mean
    summary = {
        "data": os.path.abspath(DATA),
        "baseline_mean_mse": baseline_mse,
        "samples": int(x.shape[0]),
        "train_samples": int(train.shape[0]),
        "val_samples": int(val.shape[0]),
        "steps": STEPS,
        "batch": BATCH,
        "lr": LR,
        "seeds": SEEDS,
        "device": DEVICE,
        "rows": rows,
        "vanilla_val_mse": agg("vanilla", "val_mse"),
        "z2_val_mse": agg("z2", "val_mse"),
        "ratio_z2_over_vanilla": agg("z2", "val_mse") / agg("vanilla", "val_mse"),
        "z2_mirror_commute_max": max(r["mirror_commute_max"] for r in rows if r["kind"] == "z2"),
        "vanilla_mirror_commute_max": max(r["mirror_commute_max"] for r in rows
                                          if r["kind"] == "vanilla"),
        "z2_mirror_mse_gap": abs(agg("z2", "val_mse_x") - agg("z2", "val_mse_mirror")),
        "vanilla_mirror_mse_gap": abs(agg("vanilla", "val_mse_x")
                                      - agg("vanilla", "val_mse_mirror")),
    }
    # gate: reconstruction error must not blow up (allow a 50 % regression -- the
    # point of T7 is equivariance, not beating the vanilla net on raw MSE) and must
    # be far better than the "predict the mean" baseline; the mirror chain must be
    # consistent to float32 precision.
    summary["gate_recon_ok"] = bool(
        summary["ratio_z2_over_vanilla"] <= 1.5
        and summary["z2_val_mse"] < 0.5 * baseline_mse)
    summary["gate_mirror_ok"] = bool(summary["z2_mirror_commute_max"] < 1e-3)

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "recon_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print("\n[check_recon] predict-the-mean baseline val_mse=%.6f" % baseline_mse)
    print("[check_recon] vanilla val_mse=%.6f  z2 val_mse=%.6f  ratio=%.3f"
          % (summary["vanilla_val_mse"], summary["z2_val_mse"],
             summary["ratio_z2_over_vanilla"]))
    print("[check_recon] mirror commute: z2=%.3e (want ~0)  vanilla=%.3e (unconstrained)"
          % (summary["z2_mirror_commute_max"], summary["vanilla_mirror_commute_max"]))
    print("[check_recon] mirror MSE gap: z2=%.3e  vanilla=%.3e"
          % (summary["z2_mirror_mse_gap"], summary["vanilla_mirror_mse_gap"]))
    ok = summary["gate_recon_ok"] and summary["gate_mirror_ok"]
    print("T7 RECONSTRUCTION: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

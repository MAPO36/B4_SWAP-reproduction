"""Quick diagnostic: can the Z2 auto-encoder fit at all?

Overfits a handful of real depth frames with both the vanilla and the Z2
auto-encoder and prints the loss curve plus output statistics, so a structural
bug (no gradient / wrong scale / broken decoder) is separable from a purely
optimisation issue (learning rate, budget).
"""
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
DATA = os.environ.get("DATA", os.path.join(WMP_ROOT, "../workSpace/runs/T7/depth_samples.npy"))
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
LR = float(os.environ.get("LR", "3e-4"))
STEPS = int(os.environ.get("STEPS", "1200"))
N = int(os.environ.get("N", "128"))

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


def main():
    data = torch.from_numpy(np.load(DATA).astype(np.float32)).to(DEVICE)[:N]
    print("[debug_fit] data=%r mean=%.4f var=%.4f" % (tuple(data.shape), float(data.mean()),
                                                      float(data.var())))
    print("[debug_fit] predict-the-mean MSE baseline = %.6f" % float(data.var()))

    for kind in ("vanilla", "z2"):
        torch.manual_seed(0)
        enc, dec = build(kind)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=LR)
        print("\n== %s (lr=%g, steps=%d) ==" % (kind, LR, STEPS))
        for step in range(STEPS + 1):
            rec = dec(enc(data.clone().unsqueeze(1)))
            loss = F.mse_loss(rec, data.unsqueeze(1))
            if step % max(STEPS // 6, 1) == 0:
                print("  step %5d  mse=%.6f  rec[min/mean/max]=%.3f/%.3f/%.3f"
                      % (step, float(loss), float(rec.min()), float(rec.mean()),
                         float(rec.max())), flush=True)
            if step == STEPS:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()


if __name__ == "__main__":
    main()

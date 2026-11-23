"""T7 figures: qualitative reconstruction, mirror-chain consistency, metrics.

Trains the vanilla and the Z2 auto-encoder with exactly the protocol of
`check_recon.py` (seed 0, 1500 steps, lr 3e-4, batch 64) so the per-sample
numbers in the figure match `recon_summary.json`, then writes

    fig_recon.png    depth / vanilla recon / z2 recon on three held-out frames
    fig_equiv.png    dec(enc(F x)) vs F dec(enc(x)) for z2 (left, ~0) and vanilla
    fig_metrics.png  validation MSE per seed + mirror-chain residual (log scale)

Run from the WMP repo root:

    python ../workSpace/tools/t7/make_t7_figures.py
"""
import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
RUN = os.path.join(WMP_ROOT, "../workSpace/runs/T7")
DATA = os.environ.get("DATA", os.path.join(RUN, "depth_samples.npy"))
OUT = os.environ.get("OUT", "/home/ubuntu/B4_2025/Materials/SWAP-lite/T7/figures")
STEPS = int(os.environ.get("STEPS", "1500"))
BATCH = int(os.environ.get("BATCH", "64"))
LR = float(os.environ.get("LR", "3e-4"))
DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")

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
    return dec(enc(x.clone().unsqueeze(1)))


def train_one(kind, train):
    torch.manual_seed(0)
    enc, dec = build(kind)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=LR)
    n = train.shape[0]
    for _ in range(STEPS):
        idx = torch.randint(0, n, (BATCH,), device=DEVICE)
        xb = train[idx]
        rec = forward(enc, dec, xb)
        loss = F.mse_loss(rec, xb.unsqueeze(1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    enc.eval()
    dec.eval()
    return enc, dec


def main():
    os.makedirs(OUT, exist_ok=True)
    data = torch.from_numpy(np.load(DATA).astype(np.float32)).to(DEVICE)
    g = torch.Generator().manual_seed(1234)
    perm = torch.randperm(data.shape[0], generator=g)
    n_val = int(data.shape[0] * 0.2)
    val, train = data[perm[:n_val]], data[perm[n_val:]]
    print("[fig] data=%r train=%d val=%d" % (tuple(data.shape), train.shape[0], val.shape[0]))

    models = {}
    for kind in ("vanilla", "z2"):
        models[kind] = train_one(kind, train)
        print("[fig] trained %s" % kind, flush=True)

    with torch.no_grad():
        xb = val[:6]
        rec_v = forward(*models["vanilla"], xb)
        rec_z = forward(*models["z2"], xb)
        per_v = ((rec_v - xb.unsqueeze(1)) ** 2).mean(dim=(1, 2, 3, 4))
        per_z = ((rec_z - xb.unsqueeze(1)) ** 2).mean(dim=(1, 2, 3, 4))

        xm = z2.mirror_image(xb.unsqueeze(1))
        z_mirror_in = models["z2"][1](models["z2"][0](xm))
        z_mirror_out = z2.mirror_image(models["z2"][1](models["z2"][0](xb.unsqueeze(1))))
        v_mirror_in = models["vanilla"][1](models["vanilla"][0](xm))
        v_mirror_out = z2.mirror_image(
            models["vanilla"][1](models["vanilla"][0](xb.unsqueeze(1))))

    vmin, vmax = -0.5, 0.5

    # ---------------------------------------------------------------- fig_recon
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.6), dpi=150)
    for j in range(3):
        inp = xb[j, :, :, 0].cpu().numpy()
        axes[0, j].imshow(inp, cmap="gray", vmin=vmin, vmax=vmax)
        axes[0, j].set_title("depth input", fontsize=10)
        axes[1, j].imshow(rec_v[j, 0, :, :, 0].cpu().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
        axes[1, j].set_title("vanilla recon  mse=%.2e" % per_v[j], fontsize=10)
        axes[2, j].imshow(rec_z[j, 0, :, :, 0].cpu().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
        axes[2, j].set_title("Z2 recon  mse=%.2e" % per_z[j], fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("T7 auto-encoder reconstruction on real Go2 LHR depth frames "
                 "(held-out, %d train steps, seed 0)" % STEPS, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    p = os.path.join(OUT, "fig_recon.png")
    fig.savefig(p)
    plt.close(fig)
    print("[fig] wrote", p)

    # ---------------------------------------------------------------- fig_equiv
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), dpi=150)
    rows = [("Z2 (R2)", z_mirror_in, z_mirror_out),
            ("vanilla (R0/R1)", v_mirror_in, v_mirror_out)]
    for i, (name, a, b) in enumerate(rows):
        diff = (a - b).abs()
        scale = 1e4 if name.startswith("Z2") else 1.0
        axes[i, 0].imshow(a[0, 0, :, :, 0].cpu().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
        axes[i, 0].set_title("%s: recon of mirrored depth" % name, fontsize=10)
        axes[i, 1].imshow(b[0, 0, :, :, 0].cpu().numpy(), cmap="gray", vmin=vmin, vmax=vmax)
        axes[i, 1].set_title("mirror of recon of depth", fontsize=10)
        im = axes[i, 2].imshow(diff[0, 0, :, :, 0].cpu().numpy() * scale, cmap="magma")
        axes[i, 2].set_title("|difference| x%g   max=%.2e" % (scale, float(diff.max())),
                             fontsize=10)
        fig.colorbar(im, ax=axes[i, 2], fraction=0.046, pad=0.04)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("T7 mirror chain:  dec(enc(F x))  vs  F dec(enc(x))", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(OUT, "fig_equiv.png")
    fig.savefig(p)
    plt.close(fig)
    print("[fig] wrote", p)

    # -------------------------------------------------------------- fig_metrics
    summary_path = os.path.join(RUN, "recon_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            s = json.load(fh)
        rows = s["rows"]
        van = [r["val_mse"] for r in rows if r["kind"] == "vanilla"]
        zed = [r["val_mse"] for r in rows if r["kind"] == "z2"]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=150)
        ax = axes[0]
        ax.bar([0, 1], [np.mean(van), np.mean(zed)], yerr=[np.std(van), np.std(zed)],
               capsize=4, color=["#9aa7b8", "#2f7d4f"])
        for i, ys in enumerate((van, zed)):
            ax.scatter([i] * len(ys), ys, color="k", s=12, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["vanilla\n(R0-LHR / R1 path)", "Z2\n(R2 path)"])
        ax.set_ylabel("held-out reconstruction MSE (log scale)")
        ax.set_yscale("log")
        ax.set_title("reconstruction error (mean +/- sd over %d seeds)" % len(van), fontsize=10)
        ax.axhline(s["baseline_mean_mse"], ls="--", c="r", lw=1,
                   label="predict-the-mean baseline (%.3f)" % s["baseline_mean_mse"])
        for i, ys in enumerate((van, zed)):
            ax.text(i, np.mean(ys) * 1.35, "%.2e" % np.mean(ys), ha="center", fontsize=9)
        ax.legend(fontsize=8)
        ax = axes[1]
        vals = [s["z2_mirror_commute_max"], s["vanilla_mirror_commute_max"]]
        ax.bar([0, 1], vals, color=["#2f7d4f", "#9aa7b8"])
        ax.set_yscale("log")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Z2", "vanilla"])
        ax.set_ylabel("max |dec(enc(F x)) - F dec(enc(x))|")
        ax.set_title("mirror-chain residual (lower = equivariant)", fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.2, "%.1e" % v, ha="center", fontsize=9)
        fig.tight_layout()
        p = os.path.join(OUT, "fig_metrics.png")
        fig.savefig(p)
        plt.close(fig)
        print("[fig] wrote", p)
    else:
        print("[fig] no recon_summary.json, skipped fig_metrics")


if __name__ == "__main__":
    main()

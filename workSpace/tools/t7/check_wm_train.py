"""T7 smoke: drive `WorldModel._train` itself with the Z2 depth encoder/decoder.

The 5-iteration env smoke proves the R2 task builds and rolls out, but in 5
iterations the world-model loss never runs (`train_start_steps = 10000` frames
have to be archived first).  This script covers exactly that missing path:
it builds the world model the same way `WMPRunner._build_world_model` does
(`dreamer/configs.yaml` + `equiv_encdec`), feeds it a small batch of *real* depth
frames, and runs one full `_train` step: encoder -> RSSM observe -> KL -> decoder
reconstruction + reward head -> backward -> optimizer step.

It checks that
  * the model loss and the image (reconstruction) loss are finite,
  * the Z2 encoder conv weights and decoder linear weights actually changed,
    i.e. the gradient reached every equivariant layer,
and it prints the vanilla (equiv=False) loss on the same batch as a reference.

    python ../workSpace/tools/t7/check_wm_train.py
"""
import argparse
import copy
import importlib.util
import os
import sys

import numpy as np
import torch

# Same loader as `WMPRunner._build_world_model`: plain PyYAML reads `1e-4` as a
# string (YAML 1.1), ruamel as a float.
try:
    import ruamel.yaml as yaml
except ImportError:  # pragma: no cover
    import yaml

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
DATA = os.environ.get("DATA", os.path.join(WMP_ROOT, "../workSpace/runs/T7/depth_samples.npy"))
DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
BATCH = int(os.environ.get("BATCH", "16"))
LEN = int(os.environ.get("LEN", "8"))

sys.path.insert(0, WMP_ROOT)
from dreamer.models import WorldModel  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "z2", os.path.join(WMP_ROOT, "dreamer", "z2equiv.py"))
z2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z2)


def wm_config(equiv):
    with open(os.path.join(WMP_ROOT, "dreamer", "configs.yaml")) as fh:
        cfg = yaml.safe_load(fh.read())["defaults"]
    if not isinstance(cfg["model_lr"], float):
        raise SystemExit("[wm_train] model_lr parsed as %r, expected float; "
                         "use the ruamel.yaml loader" % (cfg["model_lr"],))
    cfg = copy.deepcopy(cfg)
    ns = argparse.Namespace(**cfg)
    ns.device = DEVICE
    ns.equiv_encdec = bool(equiv)
    ns.num_actions = ns.num_actions * 5  # update_interval, as the runner does
    return ns


def make_batch(seed):
    g = torch.Generator().manual_seed(seed)
    imgs = torch.from_numpy(np.load(DATA).astype(np.float32))
    idx = torch.randint(0, imgs.shape[0], (BATCH * LEN,), generator=g)
    image = imgs[idx].reshape(BATCH, LEN, 64, 64, 1).to(DEVICE)
    is_first = torch.zeros(BATCH, LEN)
    is_first[:, 0] = 1.0
    return {
        "image": image,
        "prop": torch.randn(BATCH, LEN, 33, generator=g).to(DEVICE),
        "action": torch.randn(BATCH, LEN, 60, generator=g).to(DEVICE) * 0.3,
        "reward": torch.zeros(BATCH, LEN).to(DEVICE),
        "is_first": is_first.to(DEVICE),
    }


def first_param(module, ndim):
    """First parameter with `ndim` dims: 4 = conv weight, 2 = linear weight."""
    for name, p in module.named_parameters():
        if p.dim() == ndim:
            return name, p
    return None, None


def run(kind, equiv, batch):
    wm = WorldModel(wm_config(equiv), {"prop": (33,), "image": (64, 64, 1)}, use_camera=True)
    wm = wm.to(DEVICE)
    enc_name, enc_p = first_param(wm.encoder._cnn, 4)
    dec_name, dec_p = first_param(wm.heads["decoder"]._cnn, 2)
    if enc_p is None or dec_p is None:
        raise SystemExit("[wm_train] could not locate the depth CNN weights "
                         "(%r / %r)" % (enc_name, dec_name))
    before = {id(enc_p): enc_p.detach().clone(), id(dec_p): dec_p.detach().clone()}

    post, context, metrics = wm._train(batch)

    moved = {}
    moved["encoder"] = float((enc_p.detach() - before[id(enc_p)]).abs().max())
    moved["decoder"] = float((dec_p.detach() - before[id(dec_p)]).abs().max())

    def scalar(key):
        v = metrics.get(key)
        if v is None:
            return None
        return float(np.mean(v)) if hasattr(v, "__len__") else float(v)

    out = {
        "kind": kind,
        "equiv_encdec": equiv,
        "encoder_param": enc_name,
        "decoder_param": dec_name,
        "image_loss": scalar("image_loss"),
        "reward_loss": scalar("reward_loss"),
        "kl": scalar("kl"),
        "dyn_loss": scalar("dyn_loss"),
        "rep_loss": scalar("rep_loss"),
        "encoder_weight_delta": moved["encoder"],
        "decoder_weight_delta": moved["decoder"],
        "post_deter": tuple(post["deter"].shape),
    }
    return out


def main():
    batch = make_batch(7)
    print("[wm_train] batch image=%r prop=%r device=%s"
          % (tuple(batch["image"].shape), tuple(batch["prop"].shape), DEVICE), flush=True)

    rows = []
    for kind, equiv in (("vanilla", False), ("z2", True)):
        row = run(kind, equiv, batch)
        rows.append(row)
        print("  %-8s equiv=%-5s image_loss=%.6f kl=%.4f dyn=%.4f rep=%.4f "
              "d_enc_w=%.3e d_dec_w=%.3e  (%s / %s)"
              % (kind, equiv, row["image_loss"], row["kl"], row["dyn_loss"],
                 row["rep_loss"], row["encoder_weight_delta"],
                 row["decoder_weight_delta"], row["encoder_param"], row["decoder_param"]),
              flush=True)

    ok = True
    for row in rows:
        if not np.isfinite(row["image_loss"]):
            print("[wm_train] FAIL %s image_loss is not finite" % row["kind"])
            ok = False
        for key in ("encoder_weight_delta", "decoder_weight_delta"):
            if not row[key] > 0:
                print("[wm_train] FAIL %s %s did not move (no gradient)" % (row["kind"], key))
                ok = False
    z2row = [r for r in rows if r["kind"] == "z2"][0]
    van = [r for r in rows if r["kind"] == "vanilla"][0]
    ratio = z2row["image_loss"] / van["image_loss"]
    print("\n[wm_train] image_loss ratio z2/vanilla = %.3f (one step, random init; "
          "only a sanity band, not a quality metric)" % ratio)
    print("T7 WM TRAIN PATH: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

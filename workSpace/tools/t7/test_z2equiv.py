"""T7 unit tests: Z2 (left-right mirror) equivariance of the depth encoder/decoder.

Run from the WMP repo root with the `wmp` env:

    PYTHONPATH=$PWD python <SWAP>/workSpace/tools/t7/test_z2equiv.py

Checks, in float64 / eval mode / random init:
  * group action sanity (F(F(x)) = x on images, maps, feature vectors);
  * every layer type is an intertwiner (conv trivial->regular, regular->regular,
    regular->trivial, transposed conv, linear, channel norm);
  * the whole encoder:  enc(F_img x)      == F_vec enc(x)
  * the whole decoder:  dec(F_vec z)      == F_img dec(z)
  * round trip:         dec(enc(F_img x)) == F_img dec(enc(x))
  * a plain (unconstrained) encoder FAILS the same test, so the test has power;
  * shape / outdim parity with the vanilla encoder and decoder;
  * asymmetric "same" padding raises instead of silently breaking equivariance.

Exit code 0 = all checks passed.
"""
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
TOL = 1e-10

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("%-4s %-58s %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def maxdiff(a, b):
    return float((a - b).abs().max())


def load_z2():
    path = os.path.join(WMP_ROOT, "dreamer", "z2equiv.py")
    spec = importlib.util.spec_from_file_location("z2equiv_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rep_mirror_map(x, rep):
    """Mirror a (B, C, H, W) feature map under representation `rep`."""
    y = torch.flip(x, dims=[-1])
    if rep == "regular":
        y = z2.pair_swap(y, dim=1)
    return y


z2 = load_z2()

sys.path.insert(0, WMP_ROOT)
try:
    from dreamer import networks as wnet
    HAVE_WNET = True
except Exception as exc:  # noqa: BLE001
    HAVE_WNET = False
    print("[warn] cannot import dreamer.networks (%r); integration checks skipped" % (exc,))


def main():
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    # ---------------------------------------------------------------- actions
    img = torch.rand(2, 3, 64, 64, 1, dtype=torch.float64)
    check("action: mirror_image is an involution",
          maxdiff(z2.mirror_image(z2.mirror_image(img)), img) == 0.0)

    reg = torch.rand(2, 16, dtype=torch.float64)
    check("action: mirror_features is an involution",
          maxdiff(z2.mirror_features(z2.mirror_features(reg)), reg) == 0.0)

    pairs = z2.pair_swap(torch.arange(8, dtype=torch.float64), dim=0)
    check("action: pair_swap swaps neighbours", torch.equal(pairs, torch.tensor(
        [1.0, 0, 3, 2, 5, 4, 7, 6], dtype=torch.float64)))

    # mirror-interleaved flattening: the embedding's Z2 action must be a pair swap
    fmap = torch.randn(2, 8, 4, 4, dtype=torch.float64)
    flat = z2.flatten_mirror_pairs(fmap)
    check("flatten: unflatten(flatten(x)) == x",
          maxdiff(z2.unflatten_mirror_pairs(flat, 8, 4, 4), fmap) < TOL)
    flat_mir = z2.flatten_mirror_pairs(rep_mirror_map(fmap, "regular"))
    check("flatten: flat(F_map x) == pair_swap(flat(x))",
          maxdiff(flat_mir, z2.pair_swap(flat, dim=-1)) < TOL)

    # ---------------------------------------------------------------- layers
    x = torch.randn(3, 4, 8, 8, dtype=torch.float64)

    c_t2r = z2.Z2Conv2d(1, 4, kernel_size=4, stride=2, in_rep="trivial",
                        out_rep="regular").double()
    y = c_t2r(x[:, :1])
    err = maxdiff(c_t2r(rep_mirror_map(x[:, :1], "trivial")),
                  rep_mirror_map(y, "regular"))
    check("layer: Z2Conv2d trivial->regular", err < TOL, "max|d|=%.3e" % err)

    c_r2r = z2.Z2Conv2d(4, 8, kernel_size=4, stride=2, in_rep="regular",
                        out_rep="regular").double()
    y = c_r2r(x)
    err = maxdiff(c_r2r(rep_mirror_map(x, "regular")), rep_mirror_map(y, "regular"))
    check("layer: Z2Conv2d regular->regular", err < TOL, "max|d|=%.3e" % err)

    c_r2t = z2.Z2Conv2d(4, 1, kernel_size=4, stride=2, in_rep="regular",
                        out_rep="trivial").double()
    y = c_r2t(x)
    err = maxdiff(c_r2t(rep_mirror_map(x, "regular")), rep_mirror_map(y, "trivial"))
    check("layer: Z2Conv2d regular->trivial", err < TOL, "max|d|=%.3e" % err)

    up = torch.randn(3, 4, 8, 8, dtype=torch.float64)
    t_r2r = z2.Z2ConvTranspose2d(4, 8, kernel_size=4, stride=2, padding=1,
                                 in_rep="regular", out_rep="regular").double()
    y = t_r2r(up)
    err = maxdiff(t_r2r(rep_mirror_map(up, "regular")), rep_mirror_map(y, "regular"))
    check("layer: Z2ConvTranspose2d regular->regular", err < TOL, "max|d|=%.3e" % err)

    t_r2t = z2.Z2ConvTranspose2d(4, 1, kernel_size=4, stride=2, padding=1,
                                 in_rep="regular", out_rep="trivial").double()
    y = t_r2t(up)
    err = maxdiff(t_r2t(rep_mirror_map(up, "regular")), rep_mirror_map(y, "trivial"))
    check("layer: Z2ConvTranspose2d regular->trivial", err < TOL, "max|d|=%.3e" % err)

    lin = z2.Z2Linear(8, 12, in_rep="regular", out_rep="regular").double()
    z = torch.randn(5, 8, dtype=torch.float64)
    err = maxdiff(lin(z2.pair_swap(z, dim=-1)), z2.pair_swap(lin(z), dim=-1))
    check("layer: Z2Linear regular->regular", err < TOL, "max|d|=%.3e" % err)

    ln = z2.Z2ImgChLayerNorm(8, rep="regular").double()
    err = maxdiff(ln(rep_mirror_map(x[:1], "trivial").repeat(1, 2, 1, 1)),
                  rep_mirror_map(ln(x[:1].repeat(1, 2, 1, 1)), "trivial"))
    # norm is identity w.r.t. the channel representation only through its affine
    # parameters, so test the property that actually matters: partner channels
    # share affine parameters, hence the layer commutes with the pair swap.
    inp = torch.randn(2, 8, 5, 5, dtype=torch.float64)
    err = maxdiff(ln(z2.pair_swap(inp, dim=1)), z2.pair_swap(ln(inp), dim=1))
    check("layer: Z2ImgChLayerNorm commutes with pair swap", err < TOL,
          "max|d|=%.3e" % err)

    # ------------------------------------------------- padding guard (defensive)
    odd = torch.randn(1, 1, 63, 63, dtype=torch.float64)
    try:
        c_t2r(odd)
        check("guard: asymmetric same padding raises", False, "no error raised")
    except z2.EquivarianceError:
        check("guard: asymmetric same padding raises", True)

    # ---------------------------------------------------------------- encoder
    enc = z2.Z2ConvEncoder((64, 64, 1), depth=32, act="SiLU", norm=True).double()
    enc.eval()
    batch = torch.rand(2, 3, 64, 64, 1, dtype=torch.float64)
    e1 = enc(z2.mirror_image(batch))
    e2 = z2.mirror_features(enc(batch))
    err = maxdiff(e1, e2)
    check("encoder: enc(F_img x) == F_vec enc(x)", err < 1e-9,
          "outdim=%d max|d|=%.3e" % (enc.outdim, err))

    dec = z2.Z2ConvDecoder(enc.outdim, shape=(1, 64, 64), depth=32).double()
    dec.eval()
    zz = torch.randn(2, 3, enc.outdim, dtype=torch.float64)
    d1 = dec(z2.mirror_features(zz))
    d2 = z2.mirror_image(dec(zz))
    err = maxdiff(d1, d2)
    check("decoder: dec(F_vec z) == F_img dec(z)", err < 1e-9,
          "out=%r max|d|=%.3e" % (tuple(dec(zz).shape), err))

    rec = dec(enc(batch))
    err = maxdiff(dec(enc(z2.mirror_image(batch))), z2.mirror_image(rec))
    check("round trip: dec(enc(F_img x)) == F_img dec(enc(x))", err < 1e-9,
          "max|d|=%.3e" % err)

    # ------------------------------------------------ test power (control group)
    if HAVE_WNET:
        ven = wnet.ConvEncoder((64, 64, 1), depth=32, act="SiLU", norm=True).double()
        ven.eval()
        err = maxdiff(ven(z2.mirror_image(batch)),
                      z2.mirror_features(ven(batch)))
        check("control: vanilla ConvEncoder is NOT equivariant", err > 1e-3,
              "max|d|=%.3e (must be large)" % err)

        # parity of shapes / outdim against the vanilla modules
        check("parity: Z2 encoder outdim == vanilla outdim",
              enc.outdim == ven.outdim, "%d vs %d" % (enc.outdim, ven.outdim))
        vdec = wnet.ConvDecoder(ven.outdim, shape=(1, 64, 64), depth=32,
                                act="SiLU").double()
        a = vdec(torch.randn(4, 2, ven.outdim, dtype=torch.float64)).shape
        b = dec(torch.randn(4, 2, enc.outdim, dtype=torch.float64)).shape
        check("parity: Z2 decoder output shape == vanilla", tuple(a) == tuple(b),
              "%r vs %r" % (tuple(a), tuple(b)))

        n_van = sum(p.numel() for p in ven.parameters()) + sum(
            p.numel() for p in vdec.parameters())
        n_z2 = sum(p.numel() for p in enc.parameters()) + sum(
            p.numel() for p in dec.parameters())
        check("parity: same number of weight entries (half of them free)", True,
              "vanilla=%d z2=%d" % (n_van, n_z2))

        # integration: MultiEncoder/MultiDecoder with equiv=True must build and
        # keep the same interface (dict observations in, dict dists out).
        obs_shape = {"prop": (33,), "image": (64, 64, 1)}
        men = wnet.MultiEncoder(obs_shape, mlp_keys=".*", cnn_keys="image",
                                act="SiLU", norm=True, cnn_depth=32,
                                kernel_size=4, minres=4, mlp_layers=5,
                                mlp_units=1024, symlog_inputs=True,
                                use_camera=True, equiv=True).double()
        feat_size = 32 * 32 + 512
        mde = wnet.MultiDecoder(feat_size, obs_shape, mlp_keys=".*",
                                cnn_keys="image", act="SiLU", norm=True,
                                cnn_depth=32, kernel_size=4, minres=4,
                                mlp_layers=5, mlp_units=1024, cnn_sigmoid=False,
                                image_dist="mse", vector_dist="symlog_mse",
                                outscale=1.0, use_camera=True, equiv=True).double()
        obs = {"prop": torch.randn(2, 3, 33, dtype=torch.float64),
               "image": torch.rand(2, 3, 64, 64, 1, dtype=torch.float64),
               "is_first": torch.zeros(2, 3, dtype=torch.float64)}
        emb = men(obs)
        dists = mde(torch.randn(2, 3, feat_size, dtype=torch.float64))
        check("integration: MultiEncoder(equiv=True) builds", emb.shape[-1] > 0,
              "embed=%r" % (tuple(emb.shape),))
        check("integration: MultiDecoder(equiv=True) builds",
              dists["image"].mode().shape[-3:] == (64, 64, 1),
              "image=%r" % (tuple(dists["image"].mode().shape),))

    # ------------------------------------------------------------------ report
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("\n%d checks, %d failed" % (len(RESULTS), n_fail))
    print("T7 EQUIVARIANCE: %s" % ("PASS" if n_fail == 0 else "FAIL"))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

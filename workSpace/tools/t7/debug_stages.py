"""Per-stage diagnosis of the Z2 encoder / decoder equivariance."""
import importlib.util
import os
import sys

import torch

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
spec = importlib.util.spec_from_file_location(
    "z2", os.path.join(WMP_ROOT, "dreamer", "z2equiv.py"))
z2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(z2)

torch.manual_seed(0)
torch.set_grad_enabled(False)


def mir(x, rep):
    y = torch.flip(x, dims=[-1])
    if rep == "regular":
        y = z2.pair_swap(y, dim=1)
    return y


enc = z2.Z2ConvEncoder((64, 64, 1), depth=32, act="SiLU", norm=True).double()
enc.eval()

x = torch.rand(1, 64, 64, 1, dtype=torch.float64)


def stages(inp):
    y = (inp - 0.5).permute(0, 3, 1, 2)
    out = [("input", y, "trivial")]
    rep = "trivial"
    for i, m in enumerate(enc.layers):
        y = m(y)
        name = type(m).__name__ + str(i)
        if isinstance(m, z2.Z2Conv2d):
            rep = m.out_rep
        out.append((name, y, rep))
    return out


a = stages(x)
b = stages(z2.mirror_image(x))
print("%-22s %-12s %-10s %s" % ("stage", "shape", "max|d|", "verdict"))
for (n1, y1, r1), (n2, y2, r2) in zip(a, b):
    d = float((y2 - mir(y1, r1)).abs().max())
    print("%-22s %-12s %-10.3e %s" % (n1, tuple(y1.shape), d,
                                      "ok" if d < 1e-9 else "BROKEN"))

print()
print("final flat check:")
e1 = enc(z2.mirror_image(x))
e2 = z2.mirror_features(enc(x))
print("  max|d| =", float((e1 - e2).abs().max()))

print()
print("decoder:")
dec = z2.Z2ConvDecoder(enc.outdim, shape=(1, 64, 64), depth=32).double()
dec.eval()
zz = torch.randn(2, 3, enc.outdim, dtype=torch.float64)
out = dec(zz)
d1 = dec(z2.mirror_features(zz))
d2 = z2.mirror_image(out)
print("  out shape", tuple(out.shape), " max|d| =", float((d1 - d2).abs().max()))

# per-layer decoder diagnosis
y = dec._linear_layer(zz)
bt = int(torch.tensor(y.shape[:-1]).prod())
y = y.reshape(bt, dec._embed_size // 2, dec._h0 * dec._w0, 2)
y = y.permute(0, 1, 3, 2).reshape(bt, -1, dec._h0, dec._w0)
print("  after linear/map:", tuple(y.shape))
for i, m in enumerate(dec.layers):
    y = m(y)
    print("   ", i, type(m).__name__, tuple(y.shape))

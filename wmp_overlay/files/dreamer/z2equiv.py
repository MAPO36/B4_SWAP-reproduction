"""Z2 (left-right mirror) equivariant building blocks for WMP's depth world model.

SWAP-lite task T7 (R2, first module).  Hand written on purpose: `escnn` is not
available in the lab `wmp` conda env (python 3.8 / torch 2.4.1) and the group has
only two elements, so a few constraints on plain conv weights are enough.

Group Z2 = {e, r}, r = the left-right mirror of the robot.  It acts on

  * a depth image              (..., h, w, ch) -> flip the width axis,
  * a "regular" feature tensor (..., 2k)       -> swap neighbouring pairs,
    i.e. rho(r) (a_i, b_i) = (b_i, a_i) for every pair i.

Every layer in this file is an *intertwiner* by construction: the free
parameters are the raw tensors, and each forward pass projects the weights onto
the fixed-point subspace of the symmetry constraint

    W_eff[o, c, d] = 1/2 * ( W[o, c, d] + W[pout(o), pin(c), flip_w(d)] )

with `pin`/`pout` the pair swap of the input/output representation and
`flip_w` the flip of the kernel along its width axis.  Projecting instead of
re-parameterising keeps `state_dict` shapes identical to the plain layers, makes
the constraint exact for any weight (even a randomly initialised or freshly
loaded one) and needs no special casing at eval / checkpoint load time.

Why the constraint has this shape (1D sketch, width axis only): with
g(x)[o, u] = sum_c sum_d W[o, c, d] x[c, u + d] and the action
(F x)[c, u] = (rho_in x)[c, -u] = x[pin(c), -u], equivariance g(F x) = F g(x)
reads

    sum_c sum_d W[o, c, d] x[pin(c), -(u + d)]
        = sum_c sum_d W[pout(o), c, d] x[c, -u + d],

and after d -> -d on the left hand side this is exactly the equation above.
`flip_w` flips the width axis only, because r does not touch the height axis.

Padding.  Reflection equivariance needs the same padding on both sides, so every
layer asserts an *even* same-padding amount instead of silently using the
asymmetric `left = pad // 2, right = pad - pad // 2` split.  For the WMP depth
stack (64 -> 32 -> 16 -> 8 -> 4, kernel 4, stride 2) the amount is 2 everywhere,
which is fine; an odd amount raises `EquivarianceError`.
"""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TRIVIAL = "trivial"
REGULAR = "regular"


class EquivarianceError(RuntimeError):
    """Raised when a layer cannot be made exactly Z2-equivariant."""


# --------------------------------------------------------------------------- #
# group actions
# --------------------------------------------------------------------------- #
def pair_swap(x, dim=-1):
    """Swap neighbouring entries along `dim`: the regular rep of Z2."""
    if dim < 0:
        dim += x.dim()
    shape = list(x.shape)
    n = shape[dim]
    if n % 2 != 0:
        raise EquivarianceError(
            "regular representation needs an even size on dim %d, got %d" % (dim, n)
        )
    view = x.reshape(shape[:dim] + [n // 2, 2] + shape[dim + 1:])
    return torch.flip(view, dims=[dim + 1]).reshape(shape)


def mirror_image(x):
    """Mirror a depth batch laid out as (..., h, w, ch) (what WMP stores)."""
    return torch.flip(x, dims=[-2])


def mirror_map(x):
    """Mirror a feature map laid out as (..., ch, h, w) (what the convs use)."""
    return torch.flip(x, dims=[-1])


def mirror_features(x):
    """Mirror a regular feature vector laid out as (..., d), d even."""
    return pair_swap(x, dim=-1)


def flatten_mirror_pairs(x):
    """(BT, C, H, W) regular feature map -> flat vector, Z2 acts by pair swap.

    A plain channel-major flatten would keep the width reversal of the mirror as
    a *coordinate* permutation of the flat vector, so its group action would be
    "swap channel pairs AND reverse w", not a pair swap.  Laying the two members
    of a pair out as (channel 2j at w) and (channel 2j+1 at W-1-w) makes the two
    effects cancel: the flat vector's Z2 action is exactly `pair_swap`, which is
    the convention the plan asks for ("neighbouring latent dimensions are the
    left/right pair").  `unflatten_mirror_pairs` is its exact inverse.
    """
    bt, c, h, w = x.shape
    if c % 2:
        raise EquivarianceError("flatten_mirror_pairs needs an even channel count, got %d" % c)
    v = x.reshape(bt, c // 2, 2, h * w)
    even = v[:, :, 0, :]
    odd = torch.flip(v[:, :, 1, :].reshape(bt, c // 2, h, w), dims=[-1])
    return torch.stack([even, odd.reshape(bt, c // 2, h * w)], dim=-1).reshape(bt, -1)


def unflatten_mirror_pairs(v, channels, height, width):
    """Inverse of `flatten_mirror_pairs`."""
    bt = v.shape[0]
    x = v.reshape(bt, channels // 2, height * width, 2)
    even = x[..., 0].reshape(bt, channels // 2, height, width)
    odd = torch.flip(x[..., 1].reshape(bt, channels // 2, height, width), dims=[-1])
    return torch.stack([even, odd], dim=2).reshape(bt, channels, height, width)


class Sym(object):
    """A Z2 action `x -> sign * x[perm]` on a vector of length `n`.

    T7 only needed the regular representation ("swap adjacent pairs"); T8 needs
    the signed permutations of the robot's proprioception (the mirror flips the
    sign of `vy`, `wx`, `wz` and of the hip abduction joints) and a block swap
    for the discrete latent (mirroring swaps categorical `i` with `i^1`).  All of
    them are involutions, which is what makes the weight projection below an
    orthogonal projection and keeps it exact.
    """

    __slots__ = ("perm", "sign", "n")

    def __init__(self, perm=None, sign=None, n=None):
        if perm is None:
            n = int(n)
            self.perm = torch.arange(n, dtype=torch.long)
        else:
            self.perm = torch.as_tensor(perm, dtype=torch.long).reshape(-1)
            n = int(self.perm.numel())
        # The projection `0.5 * (W + T(W))` is only a projection when T is an
        # involution, so every action must be checked -- with or without signs.
        ident = torch.arange(n, dtype=torch.long)
        if not torch.equal(self.perm[self.perm], ident):
            raise EquivarianceError("permutation is not an involution")
        if sign is None:
            self.sign = None
            self.n = n
            return
        self.sign = torch.as_tensor(sign, dtype=torch.float32).reshape(-1)
        if self.sign.numel() != n:
            raise EquivarianceError(
                "sign length %d does not match permutation length %d"
                % (self.sign.numel(), n)
            )
        if not torch.allclose(self.sign * self.sign[self.perm], torch.ones(n)):
            raise EquivarianceError("signs are not a Z2 involution (sign * sign[perm] != 1)")
        self.n = n

    # -- construction ------------------------------------------------------ #
    @classmethod
    def pairs(cls, n):
        """Regular representation: swap neighbours (n must be even)."""
        if n % 2:
            raise EquivarianceError("pair action needs an even length, got %d" % n)
        idx = torch.arange(n)
        perm = torch.stack([idx[1::2], idx[0::2]], dim=1).reshape(-1)
        return cls(perm)

    @classmethod
    def blocks(cls, n, block):
        """Swap block `b` with block `b^1`, each of size `block` (n = 2B*block)."""
        if n % (2 * block):
            raise EquivarianceError(
                "block action needs n divisible by 2*%d, got %d" % (block, n)
            )
        perm = torch.arange(n).reshape(-1, block)
        perm = perm.reshape(-1, 2, block)[:, [1, 0], :].reshape(-1)
        return cls(perm)

    @classmethod
    def signed(cls, perm, sign):
        return cls(torch.as_tensor(perm, dtype=torch.long), sign)

    @classmethod
    def concat(cls, *parts):
        """Block-diagonal concatenation of actions."""
        parts = [p for p in parts if p is not None]
        if not parts:
            return None
        perm, sign, offset, any_sign = [], [], 0, False
        for p in parts:
            perm.append(p.perm + offset)
            s = p.sign if p.sign is not None else torch.ones(p.n)
            sign.append(s)
            any_sign = any_sign or p.sign is not None
            offset += p.n
        return cls(torch.cat(perm), torch.cat(sign) if any_sign else None)

    # -- use --------------------------------------------------------------- #
    def apply(self, x, dim=-1):
        dim = dim if dim >= 0 else dim + x.dim()
        y = x.index_select(dim, self.perm.to(device=x.device))
        if self.sign is not None:
            shape = [1] * x.dim()
            shape[dim] = -1
            y = y * self.sign.to(device=x.device, dtype=x.dtype).reshape(shape)
        return y

    def __len__(self):
        return self.n

    def __repr__(self):
        return "Sym(n=%d, signed=%s)" % (self.n, self.sign is not None)


def sym_of(spec, n):
    """Normalise a representation spec into a `Sym` (or None for the trivial rep).

    Accepted: None / 'trivial', 'regular' / 'pairs', an int block size, a `Sym`.
    """
    if isinstance(spec, Sym):
        if spec.n != n:
            raise EquivarianceError("action length %d != %d" % (spec.n, n))
        return spec
    if spec is None or spec == TRIVIAL:
        return None
    if spec in (REGULAR, "pairs"):
        return Sym.pairs(n)
    if isinstance(spec, int):
        return Sym.blocks(n, spec)
    raise ValueError("unknown representation %r" % (spec,))


def _apply_act(x, dim, act):
    return x if act is None else act.apply(x, dim)


# --------------------------------------------------------------------------- #
# the actions of this project (Go2 + WMP observation layout)
# --------------------------------------------------------------------------- #
# Kept here (instead of importing `rsl_rl/utils/symmetry.py`) so that `dreamer`
# stays importable on its own; the rules are identical and the T8 unit tests
# cross-check them against `symmetry.py` on the 285-dim observation.
GO2_JOINT_PERM = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
GO2_HIP_INDICES = (0, 3, 6, 9)


def go2_joint_action():
    """Mirror a 12-dim Go2 joint/action vector: swap left/right legs, negate hips."""
    sign = [(-1.0 if i in GO2_HIP_INDICES else 1.0) for i in range(12)]
    return Sym.signed(GO2_JOINT_PERM, sign)


def go2_action_stack(num_actions, action_dim=12):
    """World-model action input: `k` consecutive 12-dim actions concatenated."""
    if num_actions % action_dim:
        raise EquivarianceError(
            "num_actions %d is not a multiple of %d" % (num_actions, action_dim)
        )
    return Sym.concat(*[go2_joint_action() for _ in range(num_actions // action_dim)])


def go2_prop_action(prop_dim=33):
    """World-model proprioception: [ang_vel(3), gravity(3), cmd(3), dof_pos(12), dof_vel(12)].

    Mirrors exactly like `symmetry.mirror_obs` on the same slice of the 285-dim
    observation: ang_vel (-wx, wy, -wz), gravity (gx, -gy, gz), cmd (vx, -vy, -wz),
    joints swapped with hips negated.
    """
    if prop_dim != 33:
        raise EquivarianceError("expected the 33-dim prop layout, got %d" % prop_dim)
    return Sym.concat(
        Sym.signed([0, 1, 2], [-1.0, 1.0, -1.0]),   # ang_vel
        Sym.signed([0, 1, 2], [1.0, -1.0, 1.0]),    # projected gravity
        Sym.signed([0, 1, 2], [1.0, -1.0, -1.0]),   # commands
        go2_joint_action(),                          # dof_pos
        go2_joint_action(),                          # dof_vel
    )


def stoch_action(stoch, discrete):
    """Discrete latent: mirroring swaps categorical `i` with `i^1`.

    The `discrete` logits of one categorical are an unordered label set, so the
    pair is between categoricals, i.e. a block swap and not a pair swap.
    """
    if stoch % 2:
        raise EquivarianceError("dyn_stoch must be even for paired latents, got %d" % stoch)
    return Sym.blocks(stoch * discrete, discrete)


def feat_action(stoch, discrete, deter):
    """`get_feat` = [stoch one-hot flattened, deter] -> action on that vector."""
    return Sym.concat(stoch_action(stoch, discrete), Sym.pairs(deter))


def _project(w, act0, act1, flip_width):
    """Symmetrise `w` onto the fixed points of the Z2 weight constraint."""
    t = torch.flip(w, dims=[-1]) if flip_width else w
    t = _apply_act(t, 1, act1)
    t = _apply_act(t, 0, act0)
    return 0.5 * (w + t)


def _same_pad(size, kernel, stride, dilation=1):
    return max((math.ceil(size / stride) - 1) * stride + (kernel - 1) * dilation + 1 - size, 0)


def _weight_std(module):
    space = module.kernel_size[0] * module.kernel_size[1]
    in_num = space * module.in_channels
    out_num = space * module.out_channels
    denoms = (in_num + out_num) / 2.0
    return np.sqrt(1.0 / denoms) / 0.87962566103423978


def _init_conv(module):
    std = _weight_std(module)
    nn.init.trunc_normal_(
        module.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
    )
    if module.bias is not None:
        module.bias.data.fill_(0.0)


def _init_uniform(module, scale):
    in_num = getattr(module, "in_features", None)
    out_num = getattr(module, "out_features", None)
    if in_num is None:
        space = module.kernel_size[0] * module.kernel_size[1]
        in_num = space * module.in_channels
        out_num = space * module.out_channels
    limit = np.sqrt(3 * (scale / ((in_num + out_num) / 2.0)))
    nn.init.uniform_(module.weight.data, a=-limit, b=limit)
    if module.bias is not None:
        module.bias.data.fill_(0.0)


# --------------------------------------------------------------------------- #
# layers
# --------------------------------------------------------------------------- #
class Z2Conv2d(nn.Module):
    """Z2-equivariant same-padded convolution (stride 1 or 2)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=4,
        stride=2,
        in_rep=REGULAR,
        out_rep=REGULAR,
        bias=False,
    ):
        super(Z2Conv2d, self).__init__()
        self.in_rep, self.out_rep = in_rep, out_rep
        self._p_in = sym_of(in_rep, in_channels)
        self._p_out = sym_of(out_rep, out_channels)
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride, 0, bias=bias
        )
        self.reset_parameters()

    def reset_parameters(self):
        _init_conv(self.conv)

    def effective_weight(self):
        return _project(self.conv.weight, self._p_out, self._p_in, flip_width=True)

    def effective_bias(self):
        if self.conv.bias is None:
            return None
        return 0.5 * (self.conv.bias + _apply_act(self.conv.bias, 0, self._p_out))

    def forward(self, x):
        pad_h = _same_pad(x.shape[-2], self.conv.kernel_size[0], self.conv.stride[0])
        pad_w = _same_pad(x.shape[-1], self.conv.kernel_size[1], self.conv.stride[1])
        if pad_h % 2 or pad_w % 2:
            raise EquivarianceError(
                "same padding (%d, %d) is not symmetric; reflection equivariance "
                "would be broken. Input %r." % (pad_h, pad_w, tuple(x.shape[-2:]))
            )
        if pad_h or pad_w:
            x = F.pad(x, [pad_w // 2, pad_w // 2, pad_h // 2, pad_h // 2])
        return F.conv2d(
            x,
            self.effective_weight(),
            self.effective_bias(),
            self.conv.stride,
            0,
            self.conv.dilation,
            self.conv.groups,
        )

    def extra_repr(self):
        return "in_rep=%s, out_rep=%s" % (self.in_rep, self.out_rep)


class Z2ConvTranspose2d(nn.Module):
    """Z2-equivariant transposed convolution.

    It is the adjoint of `Z2Conv2d` with the same kernel / stride / padding, and
    the adjoint of an intertwiner is an intertwiner, so the same projection
    applies with the roles of the input and output representation swapped
    (which is why the weight is indexed [in, out, kh, kw] like torch does).
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=4,
        stride=2,
        padding=1,
        output_padding=0,
        in_rep=REGULAR,
        out_rep=REGULAR,
        bias=False,
    ):
        super(Z2ConvTranspose2d, self).__init__()
        self.in_rep, self.out_rep = in_rep, out_rep
        self._p_in = sym_of(in_rep, in_channels)
        self._p_out = sym_of(out_rep, out_channels)
        self.conv = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            output_padding,
            bias=bias,
        )
        self.reset_parameters()

    def reset_parameters(self):
        _init_conv(self.conv)

    def effective_weight(self):
        return _project(self.conv.weight, self._p_in, self._p_out, flip_width=True)

    def effective_bias(self):
        if self.conv.bias is None:
            return None
        return 0.5 * (self.conv.bias + _apply_act(self.conv.bias, 0, self._p_out))

    def forward(self, x):
        return F.conv_transpose2d(
            x,
            self.effective_weight(),
            self.effective_bias(),
            self.conv.stride,
            self.conv.padding,
            self.conv.output_padding,
            self.conv.groups,
            self.conv.dilation,
        )

    def extra_repr(self):
        return "in_rep=%s, out_rep=%s" % (self.in_rep, self.out_rep)


class Z2Linear(nn.Module):
    """Z2-equivariant linear map between (paired) feature vectors."""

    def __init__(self, in_features, out_features, in_rep=REGULAR, out_rep=REGULAR, bias=True):
        super(Z2Linear, self).__init__()
        self.in_rep, self.out_rep = in_rep, out_rep
        self._p_in = sym_of(in_rep, in_features)
        self._p_out = sym_of(out_rep, out_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        in_num, out_num = self.linear.in_features, self.linear.out_features
        std = np.sqrt(1.0 / ((in_num + out_num) / 2.0)) / 0.87962566103423978
        nn.init.trunc_normal_(
            self.linear.weight.data, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std
        )
        if self.linear.bias is not None:
            self.linear.bias.data.fill_(0.0)

    def effective_weight(self):
        return _project(self.linear.weight, self._p_out, self._p_in, flip_width=False)

    def effective_bias(self):
        if self.linear.bias is None:
            return None
        return 0.5 * (self.linear.bias + _apply_act(self.linear.bias, 0, self._p_out))

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.effective_bias())


def _tied_affine(weight, bias, act):
    """Tie a per-feature affine map so that it commutes with `act`."""
    if act is None:
        return weight, bias
    return (0.5 * (weight + act.apply(weight, 0)),
            0.5 * (bias + act.apply(bias, 0)))


class Z2ImgChLayerNorm(nn.Module):
    """`networks.ImgChLayerNorm` constrained to be Z2-equivariant.

    The original layer normalises every pixel across the channel axis and then
    applies a per-channel affine map.  The normalisation statistics are
    permutation invariant, so the layer stays equivariant iff the affine
    parameters are tied inside each channel pair.
    """

    def __init__(self, ch, rep=REGULAR, eps=1e-03):
        super(Z2ImgChLayerNorm, self).__init__()
        self._act = sym_of(rep, ch)
        self.norm = nn.LayerNorm(ch, eps=eps)

    def forward(self, x):
        weight, bias = _tied_affine(self.norm.weight, self.norm.bias, self._act)
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), weight, bias, self.norm.eps)
        return x.permute(0, 3, 1, 2)


class Z2LayerNorm(nn.Module):
    """`nn.LayerNorm` constrained to be Z2-equivariant.

    `nn.LayerNorm` normalises across the *last* axis (features, per sample); its
    statistics are invariant under any permutation of that axis, so again only
    gamma/beta have to be tied.  T8 needs this for the GRU and for the RSSM input
    / output MLPs.
    """

    def __init__(self, features, rep=REGULAR, eps=1e-03):
        super(Z2LayerNorm, self).__init__()
        self._act = sym_of(rep, features)
        if self._act is not None and self._act.sign is not None:
            # LayerNorm subtracts the scalar mean, i.e. mu * ones; a sign flip sends
            # `ones` to `sign != ones`, so no affine map can repair it.  Pure
            # permutations are fine (their mean is the same), signed ones are not --
            # fail loudly instead of training an almost-equivariant layer.
            raise EquivarianceError(
                "Z2LayerNorm cannot be equivariant under a signed action "
                "(the mean is not sign-invariant); normalise after a linear layer "
                "whose output action is a pure permutation instead"
            )
        self.norm = nn.LayerNorm(features, eps=eps)

    def forward(self, x):
        weight, bias = _tied_affine(self.norm.weight, self.norm.bias, self._act)
        return F.layer_norm(x, (x.shape[-1],), weight, bias, self.norm.eps)


# --------------------------------------------------------------------------- #
# drop-in replacements for networks.ConvEncoder / networks.ConvDecoder
# --------------------------------------------------------------------------- #
def _act(name):
    return getattr(torch.nn, name)


class Z2ConvEncoder(nn.Module):
    """Z2-equivariant counterpart of `networks.ConvEncoder`.

    Same tensor shapes and the same `outdim` as the plain encoder, so the rest
    of the world model does not change; the output vector is laid out
    pair-major, i.e. neighbouring entries are the two members of one Z2 pair.
    """

    def __init__(
        self,
        input_shape,
        depth=32,
        act="SiLU",
        norm=True,
        kernel_size=4,
        minres=4,
    ):
        super(Z2ConvEncoder, self).__init__()
        act = _act(act)
        h, w, input_ch = input_shape
        stages = int(np.log2(w) - np.log2(minres))
        in_dim = input_ch
        out_dim = depth
        layers = []
        for i in range(stages):
            layers.append(
                Z2Conv2d(
                    in_channels=in_dim,
                    out_channels=out_dim,
                    kernel_size=kernel_size,
                    stride=2,
                    in_rep=TRIVIAL if i == 0 else REGULAR,
                    out_rep=REGULAR,
                    bias=False,
                )
            )
            if norm:
                layers.append(Z2ImgChLayerNorm(out_dim, rep=REGULAR))
            layers.append(act())
            in_dim = out_dim
            out_dim *= 2
            h, w = (h + 1) // 2, (w + 1) // 2

        self.outdim = out_dim // 2 * h * w
        self._channels = in_dim
        self._spatial_h, self._spatial_w = h, w
        self.layers = nn.Sequential(*layers)

    def forward(self, obs):
        obs = obs - 0.5
        x = obs.reshape((-1,) + tuple(obs.shape[-3:]))
        x = x.permute(0, 3, 1, 2)
        x = self.layers(x)
        x = flatten_mirror_pairs(x)
        return x.reshape(list(obs.shape[:-3]) + [x.shape[-1]])


class Z2ConvDecoder(nn.Module):
    """Z2-equivariant counterpart of `networks.ConvDecoder`.

    Input: a regular feature vector whose neighbouring entries form Z2 pairs
    (this is the convention the R2 latent has to follow in T8).  Output: the
    depth image as (..., h, w, ch).
    """

    def __init__(
        self,
        feat_size,
        shape=(3, 64, 64),
        depth=32,
        act="SiLU",
        norm=True,
        kernel_size=4,
        minres=4,
        outscale=1.0,
        cnn_sigmoid=False,
        feat_act=REGULAR,
    ):
        super(Z2ConvDecoder, self).__init__()
        act = _act(act)
        input_ch, h, w = shape
        stages = int(np.log2(w) - np.log2(minres))
        h_list, w_list = [], []
        for _ in range(stages):
            h, w = (h + 1) // 2, (w + 1) // 2
            h_list.append(h)
            w_list.append(w)
        h_list = h_list[::-1]
        w_list = w_list[::-1]
        h_list.append(shape[1])
        w_list.append(shape[2])

        self._shape = shape
        self._cnn_sigmoid = cnn_sigmoid
        layer_num = len(h_list) - 1
        out_ch = h_list[0] * w_list[0] * depth * 2 ** (layer_num - 1)
        self._embed_size = out_ch
        if out_ch % 2 != 0:
            raise EquivarianceError("decoder linear output must be even, got %d" % out_ch)

        # `feat_act` is the Z2 action on the latent vector this decoder consumes.
        # T7's auto-encoder round trip uses the default (adjacent pairs, matching
        # the encoder's mirror-interleaved flattening); R2 with an equivariant RSSM
        # passes the composite stoch/deter action built by `feat_action`.
        self.feat_act = feat_act
        self._linear_layer = Z2Linear(feat_size, out_ch, in_rep=feat_act, out_rep=REGULAR)
        _init_uniform(self._linear_layer.linear, outscale)

        self._h0, self._w0 = h_list[0], w_list[0]
        in_dim = out_ch // (h_list[0] * w_list[0])
        out_dim = in_dim // 2
        self._channels = in_dim

        layers = []
        for i in range(layer_num):
            bias = False
            last = i == layer_num - 1
            if last:
                out_dim = shape[0]
                act = False
                bias = True
                norm = False
            layers.append(
                Z2ConvTranspose2d(
                    in_dim,
                    out_dim,
                    kernel_size,
                    2,
                    padding=1,
                    output_padding=0,
                    in_rep=REGULAR,
                    out_rep=TRIVIAL if (last and out_dim % 2) else REGULAR,
                    bias=bias,
                )
            )
            if norm:
                layers.append(Z2ImgChLayerNorm(out_dim, rep=REGULAR))
            if act:
                layers.append(act())
            in_dim = out_dim
            out_dim //= 2
        self.layers = nn.Sequential(*layers)
        _init_uniform(self.layers[-1].conv, outscale)

    def forward(self, features, dtype=None):
        x = self._linear_layer(features)
        bt = int(np.prod(x.shape[:-1]))
        x = unflatten_mirror_pairs(x.reshape(bt, -1), self._channels,
                                   self._h0, self._w0)
        x = self.layers(x)
        mean = x.reshape(features.shape[:-1] + self._shape)
        mean = mean.permute(0, 1, 3, 4, 2)
        if self._cnn_sigmoid:
            mean = torch.sigmoid(mean)
        return mean

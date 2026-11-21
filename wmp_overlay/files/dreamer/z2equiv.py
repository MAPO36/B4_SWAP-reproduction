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


def _perm(rep, size):
    """Index permutation of a representation, or None for the trivial one."""
    if rep == TRIVIAL:
        return None
    if rep == REGULAR:
        if size % 2 != 0:
            raise EquivarianceError(
                "regular representation needs an even channel count, got %d" % size
            )
        return True
    raise ValueError("unknown representation %r" % (rep,))


def _swap_if(x, dim, flag):
    return x if flag is None else pair_swap(x, dim=dim)


def _project(w, perm0, perm1, flip_width):
    """Symmetrise `w` onto the fixed points of the Z2 weight constraint."""
    t = torch.flip(w, dims=[-1]) if flip_width else w
    t = _swap_if(t, 1, perm1)
    t = _swap_if(t, 0, perm0)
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
        self._p_in = _perm(in_rep, in_channels)
        self._p_out = _perm(out_rep, out_channels)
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
        return 0.5 * (self.conv.bias + _swap_if(self.conv.bias, 0, self._p_out))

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
        self._p_in = _perm(in_rep, in_channels)
        self._p_out = _perm(out_rep, out_channels)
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
        return 0.5 * (self.conv.bias + _swap_if(self.conv.bias, 0, self._p_out))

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
        self._p_in = _perm(in_rep, in_features)
        self._p_out = _perm(out_rep, out_features)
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
        return 0.5 * (self.linear.bias + _swap_if(self.linear.bias, 0, self._p_out))

    def forward(self, x):
        return F.linear(x, self.effective_weight(), self.effective_bias())


class Z2ImgChLayerNorm(nn.Module):
    """`networks.ImgChLayerNorm` constrained to be Z2-equivariant.

    The original layer normalises every pixel across the channel axis and then
    applies a per-channel affine map.  The normalisation statistics are
    permutation invariant, so the layer stays equivariant iff the affine
    parameters are tied inside each channel pair.
    """

    def __init__(self, ch, rep=REGULAR, eps=1e-03):
        super(Z2ImgChLayerNorm, self).__init__()
        self._perm = _perm(rep, ch)
        self.norm = nn.LayerNorm(ch, eps=eps)

    def forward(self, x):
        weight = _swap_if(self.norm.weight, 0, self._perm) if self._perm else self.norm.weight
        bias = _swap_if(self.norm.bias, 0, self._perm) if self._perm else self.norm.bias
        if self._perm is not None:
            weight = 0.5 * (self.norm.weight + weight)
            bias = 0.5 * (self.norm.bias + bias)
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), weight, bias, self.norm.eps)
        return x.permute(0, 3, 1, 2)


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

        self._linear_layer = Z2Linear(feat_size, out_ch, in_rep=REGULAR, out_rep=REGULAR)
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

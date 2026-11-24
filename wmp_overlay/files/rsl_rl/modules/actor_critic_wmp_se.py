# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# SWAP-lite T8c: Z2-equivariant (SE-MLP) actor/critic for R3.
#
# This module keeps the exact `ActorCriticWMP` interface used by `AMPPPO` and
# `WMPRunner`, but replaces every dense layer with `dreamer.z2equiv.Z2Linear`
# and gives every input/output a matching Z2 action:
#
#   history 210 -> SE MLP -> latent 35 = [pairs(32) | signed lin-vel(3)]
#   wm feat 512 -> SE MLP -> wm latent 32 = pairs(32)
#   actor in 70 = [latent 35 | command 3 | wm latent 32] -> SE MLP -> action 12
#   critic in 317 = [critic obs 285 | wm latent 32] -> SE MLP -> scalar (trivial)
#
# The action on the 285-dim critic observation is the one implemented by
# `rsl_rl.utils.symmetry.mirror_critic_obs`: the first 50 privileged dims are
# invariant, lin/ang/gravity/command are signed, the three 12-dim joint blocks
# are swapped with hip signs, and the 17x11 heightmap is flipped along y.
#
# Notes:
#   * `std` stays the ordinary 12-dim parameter, but `update_distribution`
#     projects it onto the invariant subspace (`std = 1/2 (std + F_a(std))`),
#     so the diagonal Gaussian itself is equivariant, not just its mean.
#   * `Z2LayerNorm` is deliberately not used: LayerNorm cannot be equivariant
#     under a signed action (see `dreamer/z2equiv.py`).
"""SE-MLP actor/critic for R3 (T8c)."""

import torch
import torch.nn as nn
from torch.distributions import Normal

from dreamer import z2equiv
from dreamer.z2equiv import EquivarianceError, Sym

GO2_JOINT_PERM = z2equiv.GO2_JOINT_PERM
GO2_HIP_INDICES = z2equiv.GO2_HIP_INDICES


def _activation(name):
    table = {
        "elu": nn.ELU,
        "selu": nn.SELU,
        "relu": nn.ReLU,
        "crelu": nn.ReLU,
        "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    if name not in table:
        raise ValueError("invalid activation function: %r" % (name,))
    return table[name]()


def _se_mlp(in_dim, hidden_dims, out_dim, in_rep, out_rep, activation):
    """Stack of `Z2Linear` + elementwise activation, with pair reps on the hidden layers."""
    layers = []
    prev_dim, prev_rep = int(in_dim), in_rep
    for width in hidden_dims:
        width = int(width)
        rep = Sym.pairs(width)
        layers.append(z2equiv.Z2Linear(prev_dim, width, prev_rep, rep))
        layers.append(_activation(activation))
        prev_dim, prev_rep = width, rep
    layers.append(z2equiv.Z2Linear(prev_dim, int(out_dim), prev_rep, out_rep))
    return nn.Sequential(*layers)


def history_action(history_dim=210, frames=5, frame_dim=42):
    """Mirror action on the flat 5x42 history used by `mirror_history`."""
    if history_dim != frames * frame_dim:
        raise EquivarianceError(
            "history_dim %d != %d frames x %d" % (history_dim, frames, frame_dim)
        )
    frame = Sym.concat(
        Sym.signed([0, 1, 2], [-1.0, 1.0, -1.0]),   # base ang vel (wx, wy, wz)
        Sym.signed([0, 1, 2], [1.0, -1.0, 1.0]),    # projected gravity
        z2equiv.go2_joint_action(),                  # dof pos
        z2equiv.go2_joint_action(),                  # dof vel
        z2equiv.go2_joint_action(),                  # last actions
    )
    if len(frame) != frame_dim:
        raise EquivarianceError("history frame action has length %d" % len(frame))
    return Sym.concat(*[frame for _ in range(frames)])


def history_latent_action(latent_dim=35):
    """Action on the history encoder output: 32 paired features + signed lin vel."""
    if latent_dim != 35:
        raise EquivarianceError(
            "T8c assumes latent_dim=35 (32 pairs + 3 lin-vel), got %d" % latent_dim
        )
    return Sym.concat(
        Sym.pairs(32),
        Sym.signed([0, 1, 2], [1.0, -1.0, 1.0]),  # base linear velocity
    )


def command_action():
    """Mirror of the 3-dim command (vx, vy, wz) -> (vx, -vy, -wz)."""
    return Sym.signed([0, 1, 2], [1.0, -1.0, -1.0])


def critic_obs_action(obs_dim=285):
    """Mirror action on the 285-dim critic observation (`mirror_critic_obs`)."""
    if obs_dim != 285:
        raise EquivarianceError("T8c expects 285-dim critic obs, got %d" % obs_dim)
    # 17x11 heightmap: flip each row along the 11-wide y axis.
    height_perm = []
    for row in range(17):
        base = row * 11
        height_perm.extend(base + j for j in range(10, -1, -1))
    return Sym.concat(
        Sym(n=50),                                        # privileged dims: invariant
        Sym.signed([0, 1, 2], [1.0, -1.0, 1.0]),          # base lin vel
        Sym.signed([0, 1, 2], [-1.0, 1.0, -1.0]),         # base ang vel
        Sym.signed([0, 1, 2], [1.0, -1.0, 1.0]),          # projected gravity
        Sym.signed([0, 1, 2], [1.0, -1.0, -1.0]),         # commands
        z2equiv.go2_joint_action(),                        # dof pos
        z2equiv.go2_joint_action(),                        # dof vel
        z2equiv.go2_joint_action(),                        # actions
        Sym(height_perm),                                  # heightmap y-flip
    )


class ActorCriticWMPSE(nn.Module):
    """Z2-equivariant counterpart of `ActorCriticWMP` (same call interface)."""

    is_recurrent = False

    def __init__(self,
                 num_actor_obs,
                 num_critic_obs,
                 num_actions,
                 encoder_hidden_dims=[256, 128],
                 wm_encoder_hidden_dims=[64, 64],
                 actor_hidden_dims=[256, 128, 64],
                 critic_hidden_dims=[512, 256, 128],
                 activation='elu',
                 init_noise_std=1.0,
                 fixed_std=False,
                 latent_dim=35,
                 height_dim=187,
                 privileged_dim=53,
                 history_dim=42 * 5,
                 wm_feature_dim=512,
                 wm_latent_dim=32,
                 **kwargs):
        if kwargs:
            print("ActorCriticWMPSE.__init__ ignored unexpected arguments: " + str(
                [key for key in kwargs.keys()]))
        super(ActorCriticWMPSE, self).__init__()

        if num_actions != 12:
            raise EquivarianceError("T8c expects 12 Go2 actions, got %d" % num_actions)
        if wm_latent_dim % 2:
            raise EquivarianceError("wm_latent_dim must be even, got %d" % wm_latent_dim)
        if wm_feature_dim % 2:
            raise EquivarianceError("wm_feature_dim must be even, got %d" % wm_feature_dim)

        self.latent_dim = int(latent_dim)
        self.height_dim = int(height_dim)
        self.privileged_dim = int(privileged_dim)
        self.wm_latent_dim = int(wm_latent_dim)

        # ---- Z2 actions -------------------------------------------------- #
        self._hist_act = history_action(history_dim)
        self._latent_act = history_latent_action(latent_dim)
        self._cmd_act = command_action()
        self._wm_latent_act = Sym.pairs(wm_latent_dim)
        self._wm_feature_act = Sym.pairs(wm_feature_dim)
        self._action_act = z2equiv.go2_joint_action()
        # std is a positive scale: it is invariant under the *unsigned* joint
        # permutation (hip signs must NOT flip it, otherwise the only invariant
        # value would be zero).
        self._std_act = Sym(z2equiv.GO2_JOINT_PERM)

        self._actor_in_act = Sym.concat(
            self._latent_act, self._cmd_act, self._wm_latent_act)
        self._critic_obs_act = critic_obs_action(num_critic_obs)
        self._critic_in_act = Sym.concat(
            self._critic_obs_act, self._wm_latent_act)

        # ---- history encoder --------------------------------------------- #
        self.history_encoder = _se_mlp(
            history_dim, encoder_hidden_dims, self.latent_dim,
            self._hist_act, self._latent_act, activation)

        # ---- world-model feature encoders -------------------------------- #
        self.wm_feature_encoder = _se_mlp(
            wm_feature_dim, wm_encoder_hidden_dims, self.wm_latent_dim,
            self._wm_feature_act, self._wm_latent_act, activation)
        self.critic_wm_feature_encoder = _se_mlp(
            wm_feature_dim, wm_encoder_hidden_dims, self.wm_latent_dim,
            self._wm_feature_act, self._wm_latent_act, activation)

        # ---- policy / value ---------------------------------------------- #
        mlp_input_dim_a = self.latent_dim + 3 + self.wm_latent_dim
        mlp_input_dim_c = num_critic_obs + self.wm_latent_dim
        self.actor = _se_mlp(
            mlp_input_dim_a, actor_hidden_dims, num_actions,
            self._actor_in_act, self._action_act, activation)
        self.critic = _se_mlp(
            mlp_input_dim_c, critic_hidden_dims, 1,
            self._critic_in_act, None, activation)

        print("Actor SE-MLP: %s" % (self.actor,))
        print("Critic SE-MLP: %s" % (self.critic,))

        # ---- action noise (same convention as ActorCriticWMP) ------------ #
        self.fixed_std = fixed_std
        std = init_noise_std * torch.ones(num_actions)
        self.std = torch.tensor(std) if fixed_std else nn.Parameter(std)
        self.distribution = None
        Normal.set_default_validate_args = False

    @staticmethod
    def init_weights(sequential, scales):
        [torch.nn.init.orthogonal_(module.weight, gain=scales[idx]) for idx, module in
         enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def _actor_input(self, observations, history, wm_feature):
        latent_vector = self.history_encoder(history)
        command = observations[:, self.privileged_dim + 6:self.privileged_dim + 9]
        wm_latent_vector = self.wm_feature_encoder(wm_feature)
        return torch.concat((latent_vector, command, wm_latent_vector), dim=-1)

    def equivariant_std(self):
        """Project the per-joint std onto the action's fixed subspace.

        Standard deviations are positive scales, so they are invariant under
        the unsigned joint permutation (`F_std(std) = std`), not under the
        signed action used for the mean.  The raw `std` Parameter is left
        untouched so `AMPPPO`'s `min_std` clamp keeps working.
        """
        std = self.std.to(self.std.device)
        return 0.5 * (std + self._std_act.apply(std))

    def update_distribution(self, observations):
        mean = self.actor(observations)
        std = self.equivariant_std().to(mean.device)
        self.distribution = Normal(mean, mean * 0. + std)

    def act(self, observations, history, wm_feature, **kwargs):
        self.update_distribution(self._actor_input(observations, history, wm_feature))
        return self.distribution.sample()

    def get_latent_vector(self, observations, history, **kwargs):
        return self.history_encoder(history)

    def get_linear_vel(self, observations, history, **kwargs):
        linear_vel = self.history_encoder(history)[:, -3:]
        return linear_vel

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, history, wm_feature):
        return self.actor(self._actor_input(observations, history, wm_feature))

    def evaluate(self, critic_observations, wm_feature, **kwargs):
        wm_latent_vector = self.critic_wm_feature_encoder(wm_feature)
        concat_observations = torch.concat((critic_observations, wm_latent_vector), dim=-1)
        return self.critic(concat_observations)

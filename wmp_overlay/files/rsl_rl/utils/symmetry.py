"""Left-right mirror symmetry for the Go2 WMP policy (SWAP-lite stage 4 / R1 SymLoss).

Pure torch, no Isaac Gym dependency (imported from rsl_rl so no circular imports).

Observation layout (285 dims, see `wmp_overlay/WMP_code_map.md` §4):

    [0:50]   privileged randomization dims (contact flags/forces, gains, com, mass, etc.)
    [50:53]  base_lin_vel              (vx, vy, vz)
    [53:56]  base_ang_vel              (wx, wy, wz)
    [56:59]  projected_gravity         (gx, gy, gz)
    [59:62]  commands                  (vx, vy, wz)
    [62:74]  dof_pos                   (12, Go2 order FL,FR,RL,RR x [hip_abd, hip_flex, knee])
    [74:86]  dof_vel                   (12)
    [86:98]  actions                   (12)
    [98:285] heightmap                 (17 x 11, x by y)

History per frame (42 dims) = obs[53:59] + obs[62:98] = ang_vel(3) + gravity(3) +
dof_pos(12) + dof_vel(12) + actions(12); 5 frames = 210.

Mirror rules (plan 11-16, Table I / `Go2迁移改动清单.md` 4.4):
  base lin vel       (vx, -vy, vz)
  base ang vel       (-wx, wy, -wz)
  projected gravity  (gx, -gy, gz)
  commands           (vx, -vy, -wz)
  joint pos/vel/act  left-right leg swap, hip abduction negated:
                     permutation [3,4,5,0,1,2,9,10,11,6,7,8], hip indices [0,3,6,9]
  heightmap          flip along the y axis (17 x 11 -> flip the 11-wide axis)
"""
import torch

# Go2 joints: FL(0,1,2), FR(3,4,5), RL(6,7,8), RR(9,10,11); each leg = [hip_abd, hip_flex, knee]
GO2_MIRROR_JOINT_PERM = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
GO2_HIP_INDICES = [0, 3, 6, 9]

OBS_SLICES = {
    "lin_vel": (50, 53),
    "ang_vel": (53, 56),
    "gravity": (56, 59),
    "commands": (59, 62),
    "dof_pos": (62, 74),
    "dof_vel": (74, 86),
    "actions": (86, 98),
    "height": (98, 285),
}
HEIGHT_SHAPE = (17, 11)  # x by y

# history frame (42 dims)
HIST_SLICES = {
    "ang_vel": (0, 3),
    "gravity": (3, 6),
    "dof_pos": (6, 18),
    "dof_vel": (18, 30),
    "actions": (30, 42),
}

_JOINT_SIGN = torch.tensor(
    [1.0 if i not in GO2_HIP_INDICES else -1.0 for i in range(12)]
)


def _joint_sign(device):
    return _JOINT_SIGN.to(device=device, dtype=torch.float32)


def mirror_joint_vector(x):
    """Mirror a (..., 12) joint-space vector: swap left/right legs, negate hip abduction."""
    out = x[..., GO2_MIRROR_JOINT_PERM]
    return out * _joint_sign(x.device)


def mirror_actions(actions):
    """Mirror (..., 12) actions (same rule as joint vectors). Differentiable."""
    return mirror_joint_vector(actions)


def _mirror_vec(x, idx, sign):
    """x[..., idx] multiplied component-wise by sign."""
    y = x[..., idx].clone()
    return y * sign


def mirror_obs(obs):
    """Mirror the actor observation (285 dims). Randomized privileged dims and heightmap
    are left untouched (the actor only consumes the command slice)."""
    out = obs.clone()
    lin = OBS_SLICES["lin_vel"]
    ang = OBS_SLICES["ang_vel"]
    grav = OBS_SLICES["gravity"]
    cmd = OBS_SLICES["commands"]
    out[..., lin[0]:lin[1]] = _mirror_vec(obs, slice(lin[0], lin[1]),
                                          torch.tensor([1.0, -1.0, 1.0], device=obs.device))
    out[..., ang[0]:ang[1]] = _mirror_vec(obs, slice(ang[0], ang[1]),
                                          torch.tensor([-1.0, 1.0, -1.0], device=obs.device))
    out[..., grav[0]:grav[1]] = _mirror_vec(obs, slice(grav[0], grav[1]),
                                            torch.tensor([1.0, -1.0, 1.0], device=obs.device))
    out[..., cmd[0]:cmd[1]] = _mirror_vec(obs, slice(cmd[0], cmd[1]),
                                          torch.tensor([1.0, -1.0, -1.0], device=obs.device))
    for key in ("dof_pos", "dof_vel", "actions"):
        a, b = OBS_SLICES[key]
        out[..., a:b] = mirror_joint_vector(obs[..., a:b])
    return out


def mirror_history(history):
    """Mirror a history tensor of shape (..., 5*42) or (..., 5, 42)."""
    if history.shape[-1] == 5 * 42:
        h = history.reshape(*history.shape[:-1], 5, 42)
        flats = True
    elif history.shape[-2:] == (5, 42):
        h = history
        flats = False
    else:
        raise ValueError("unexpected history shape %s" % (tuple(history.shape),))
    out = h.clone()
    out[..., 0:3] *= torch.tensor([-1.0, 1.0, -1.0], device=h.device)  # ang vel
    out[..., 3:6] *= torch.tensor([1.0, -1.0, 1.0], device=h.device)   # gravity
    out[..., 6:18] = mirror_joint_vector(h[..., 6:18])                 # dof pos
    out[..., 18:30] = mirror_joint_vector(h[..., 18:30])               # dof vel
    out[..., 30:42] = mirror_joint_vector(h[..., 30:42])               # actions
    if flats:
        out = out.reshape(*history.shape[:-1], 210)
    return out


def mirror_heightmap(height):
    """Mirror a (..., 187) height sample vector (17 x 11, y axis is the 11-wide axis)."""
    if height.shape[-1] != 187:
        raise ValueError("unexpected heightmap dim %s" % (height.shape[-1],))
    h = height.reshape(*height.shape[:-1], *HEIGHT_SHAPE)
    return h.flip(-1).reshape(*height.shape[:-1], 187)


def mirror_critic_obs(obs):
    """Mirror a critic observation (285 dims), including the heightmap (y flip)."""
    out = mirror_obs(obs)
    a, b = OBS_SLICES["height"]
    out[..., a:b] = mirror_heightmap(obs[..., a:b])
    return out


def symloss_actor(mu_mirrored, mu):
    """L_sym = mean((mu(F(o), h) - F_a(mu(o, h)))**2)  (differentiable)."""
    return ((mu_mirrored - mirror_actions(mu)) ** 2).mean()


def sym_error_actor(mu_mirrored, mu):
    """Mean L2 symmetric error ||mu(F(o),h) - F_a(mu(o,h))||_2 (for reporting)."""
    return (mu_mirrored - mirror_actions(mu)).norm(dim=-1).mean()

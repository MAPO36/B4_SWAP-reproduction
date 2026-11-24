"""Stage T8c task config: R3 = R2 equivariant world model + SE-MLP actor/critic.

R3 definition (11-16 plan, stage 6A):

  * the depth world model is the R2 model (T7 SE-CNN + T8 SE-GRU / paired latents);
  * the actor and critic are replaced by `ActorCriticWMPSE` (SE-MLP), so that
        mu(F_obs(o), F_l(h)) = F_act(mu(o, h))
        V(F_obs(o),  F_l(h)) = V(o, h)
    with `h` = the paired world-model latent and `sg(h)`;
  * trained from scratch for 10k iterations on the same fixed-LHR terrain.  Do not
    load R0-LHR/R1/R2 checkpoints: R3's policy has different parameter shapes.

The switch is `equiv_policy` on the env config; `WMPRunner` picks
`ActorCriticWMPSE` when it is True.  R0/R1/R2 leave it False and keep the plain
`ActorCriticWMP` bit-for-bit.

Run:
  MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R3 \
    python train_lhr.py --task=go2_amp_lhr_r3 --headless --num_envs=512 --sim_device=cuda:0
"""
from legged_gym.envs.go2.go2_amp_lhr_r2_config import (
    GO2AMPLHRR2Cfg,
    GO2AMPLHRR2CfgPPO,
)


class GO2AMPLHRR3Cfg(GO2AMPLHRR2Cfg):
    """Same terrain/env as R2; the actor/critic become Z2-equivariant SE-MLPs."""

    # SWAP-lite: T8c / R3 = R2 world model + SE-MLP actor/critic.
    equiv_policy = True


class GO2AMPLHRR3CfgPPO(GO2AMPLHRR2CfgPPO):
    class runner(GO2AMPLHRR2CfgPPO.runner):
        run_name = 'R3'
        experiment_name = 'go2_lhr_example'

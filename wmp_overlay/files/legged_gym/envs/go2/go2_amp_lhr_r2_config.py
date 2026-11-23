"""Stage T7/T8 task config: R2 = Z2-equivariant world model + plain actor-critic.

R2 definition (11-16 plan, stage 5):

  * the depth world model is made left-right (Z2) equivariant -- encoder/decoder
    (T7, `dreamer/z2equiv.py`) and, once T8 lands, the GRU / paired latents;
  * the actor/critic stay the **plain** MLP of R0-LHR.  Do NOT reuse the R3
    SE-MLP here, and do not load R0-LHR/R1 checkpoints: R2 trains from scratch on
    the same fixed-LHR terrain with the same budget (512 env x 10k).

The switch is `equiv_encdec` on the env config.  `WMPRunner._build_world_model()`
copies it onto the world-model config and `dreamer.models.WorldModel` forwards it
to `MultiEncoder`/`MultiDecoder`, so a checkpoint always reloads with the
architecture it was trained with (R0-LHR / R1 leave it False).

Run:
  MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R2 \
    python train_lhr.py --task=go2_amp_lhr_r2 --headless --num_envs=512 --sim_device=cuda:0
"""
from legged_gym.envs.go2.go2_amp_lhr_config import GO2AMPLHRCfg, GO2AMPLHRCfgPPO


class GO2AMPLHRR2Cfg(GO2AMPLHRCfg):
    """Same terrain/env as R0-LHR; the world model becomes Z2-equivariant."""

    # SWAP-lite: R2 = equivariant world model (encoder/decoder from T7, RSSM from T8).
    equiv_encdec = True   # T7: Z2ConvEncoder / Z2ConvDecoder depth CNN
    equiv_rssm = True     # T8: SE-GRU + paired latent + SE prior/posterior


class GO2AMPLHRR2CfgPPO(GO2AMPLHRCfgPPO):
    class runner(GO2AMPLHRCfgPPO.runner):
        run_name = 'R2'
        experiment_name = 'go2_lhr_example'

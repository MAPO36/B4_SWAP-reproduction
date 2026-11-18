"""Stage 4 task config: R1 = R0-LHR network + SymLoss soft consistency penalty.

R1 definition (11-16 plan, 阶段 4):
  * exactly the same普通 WMP + 普通 MLP actor/critic as R0-LHR (no SE layers, no other
    architecture change);
  * only the PPO loss gains a soft mirror-consistency term
        L_sym = mean((mu(F_obs(o), h) - F_act(mu(o, h)))**2),  h fixed / detached,
    optionally + sym_beta * value-function term (default 0);
  * trained from scratch for 10k iterations on the same LHR terrain curriculum.

The implementation lives in `rsl_rl/utils/symmetry.py` (mirror rules) and
`rsl_rl/algorithms/amp_ppo.py` (loss term); `train_lhr.py` merely selects the task and
tilt. Run:
  MAX_ITERS=1000 MAX_ENVS=512 SAVE_INTERVAL=250 RUN_NAME=R1 LAMBDA_SYM=0.05 \
    python train_lhr.py --task=go2_amp_lhr_r1 --headless --num_envs=512 --sim_device=cuda:0
"""
from legged_gym.envs.go2.go2_amp_lhr_config import GO2AMPLHRCfg, GO2AMPLHRCfgPPO


class GO2AMPLHRR1Cfg(GO2AMPLHRCfg):
    """Same environment/terrain as R0-LHR (fixed 10 deg LHR), only the PPO loss changes."""


class GO2AMPLHRR1CfgPPO(GO2AMPLHRCfgPPO):
    class algorithm(GO2AMPLHRCfgPPO.algorithm):
        # SymLoss (stage 4 / R1): soft mirror penalty on the actor output
        symloss_enabled = True
        lambda_sym = 0.05   # from the plan's 0.01~0.1 range; tune on the 1k smoke if needed
        sym_beta = 0.0      # optional value-function term, default off (actor-only SymLoss)

    class runner(GO2AMPLHRCfgPPO.runner):
        run_name = 'R1'
        experiment_name = 'go2_lhr_example'

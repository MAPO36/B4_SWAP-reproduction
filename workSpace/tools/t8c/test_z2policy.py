"""T8c unit tests: SE-MLP actor/critic equivariance (CPU, float64).

Run from the WMP repo root (or with PYTHONPATH=$PWD):

    python ../workSpace/tools/t8c/test_z2policy.py

Checks (100 random inputs):
  * every T8c action is an involution: F(F(x)) = x;
  * history encoder:       E_h(F_h(h)) = F_l(E_h(h));
  * wm feature encoder:    E_w(F_w(w)) = F_l(E_w(w));
  * actor mean:            mu(F_obs(o), F_h(h), F_w(w)) = F_a(mu(o,h,w));
  * critic value:          V(F_critic(o), F_w(w)) = V(o,w);
  * linear-vel head:       v(F_h(h)) = F_v(v(h));
  * control: the plain `ActorCriticWMP` fails the actor test by a large margin.
"""
import importlib.util
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
WMP = ROOT / "WMP"
sys.path.insert(0, str(WMP))

from dreamer import z2equiv  # noqa: E402

# import symmetry.py without going through rsl_rl/__init__ (which may pull Isaac Gym)
_sym_spec = importlib.util.spec_from_file_location(
    "swap_symmetry", WMP / "rsl_rl/utils/symmetry.py")
symmetry = importlib.util.module_from_spec(_sym_spec)
_sym_spec.loader.exec_module(symmetry)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_se = _load(ROOT / "wmp_overlay/files/rsl_rl/modules/actor_critic_wmp_se.py", "ac_se")
_plain = _load(WMP / "rsl_rl/modules/actor_critic_wmp.py", "ac_plain")

ActorCriticWMPSE = _se.ActorCriticWMPSE
ActorCriticWMP = _plain.ActorCriticWMP

CHECKS = [0, 0]


def check(name, cond, detail=""):
    CHECKS[0] += 1
    if cond:
        CHECKS[1] += 1
        print("PASS %-62s %s" % (name, detail))
    else:
        print("FAIL %-62s %s" % (name, detail))
        raise SystemExit(1)


def maxerr(a, b):
    return float((a - b).abs().max())


def build(cls, seed=0):
    torch.manual_seed(seed)
    model = cls(
        num_actor_obs=285,
        num_critic_obs=285,
        num_actions=12,
        encoder_hidden_dims=[256, 128],
        wm_encoder_hidden_dims=[64, 64],
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
        fixed_std=False,
        latent_dim=35,
        height_dim=187,
        privileged_dim=53,
        history_dim=210,
        wm_feature_dim=512,
        wm_latent_dim=32,
    ).double()
    model.eval()
    return model


def main():
    model = build(ActorCriticWMPSE)
    actions = {
        "history": model._hist_act,
        "history_latent": model._latent_act,
        "actor_input": model._actor_in_act,
        "critic_obs": model._critic_obs_act,
        "critic_input": model._critic_in_act,
        "wm_feature": model._wm_feature_act,
        "wm_latent": model._wm_latent_act,
        "action": model._action_act,
    }
    for name, act in actions.items():
        x = torch.randn(act.n, dtype=torch.float64)
        err = maxerr(act.apply(act.apply(x)), x)
        check("action is an involution: %s" % name, err < 1e-12, "max|d|=%.2e" % err)

    lin_act = z2equiv.Sym.signed([0, 1, 2], [1.0, -1.0, 1.0])
    actor_err = wm_enc_err = hist_err = vel_err = crit_err = 0.0
    n = 100
    with torch.no_grad():
        for _ in range(n):
            obs = torch.randn(2, 285, dtype=torch.float64)
            hist = torch.randn(2, 210, dtype=torch.float64)
            wm = torch.randn(2, 512, dtype=torch.float64)

            obs_m = symmetry.mirror_obs(obs)
            hist_m = symmetry.mirror_history(hist)
            wm_m = model._wm_feature_act.apply(wm)
            crit_m = symmetry.mirror_critic_obs(obs)

            mu = model.act_inference(obs, hist, wm)
            mu_m = model.act_inference(obs_m, hist_m, wm_m)
            actor_err = max(actor_err, maxerr(mu_m, model._action_act.apply(mu)))

            v = model.evaluate(obs, wm)
            v_m = model.evaluate(crit_m, wm_m)
            crit_err = max(crit_err, maxerr(v_m, v))

            h = model.history_encoder(hist)
            h_m = model.history_encoder(hist_m)
            hist_err = max(hist_err, maxerr(h_m, model._latent_act.apply(h)))

            w = model.wm_feature_encoder(wm)
            w_m = model.wm_feature_encoder(wm_m)
            wm_enc_err = max(wm_enc_err, maxerr(w_m, model._wm_latent_act.apply(w)))

            lv = model.get_linear_vel(obs, hist)
            lv_m = model.get_linear_vel(obs_m, hist_m)
            vel_err = max(vel_err, maxerr(lv_m, lin_act.apply(lv)))

    check("history encoder commutes with F_h / F_l", hist_err < 1e-9,
          "max|d|=%.2e (n=%d)" % (hist_err, n))
    check("wm feature encoder commutes with F_w / F_l", wm_enc_err < 1e-9,
          "max|d|=%.2e (n=%d)" % (wm_enc_err, n))
    check("actor mean mu(F_obs(o),F_h(h),F_w(w)) = F_a(mu)", actor_err < 1e-9,
          "max|d|=%.2e (n=%d)" % (actor_err, n))
    check("critic V(F_critic(o),F_w(w)) = V(o,w)", crit_err < 1e-9,
          "max|d|=%.2e (n=%d)" % (crit_err, n))
    check("linear-vel head mirrors as a signed 3-vector", vel_err < 1e-9,
          "max|d|=%.2e (n=%d)" % (vel_err, n))

    # Control: a plain MLP with the same shapes is NOT equivariant.  This proves
    # the test is not vacuous (same check as T8's plain-RSSM control).
    plain = build(ActorCriticWMP)
    with torch.no_grad():
        obs = torch.randn(2, 285, dtype=torch.float64)
        hist = torch.randn(2, 210, dtype=torch.float64)
        wm = torch.randn(2, 512, dtype=torch.float64)
        mu = plain.act_inference(obs, hist, wm)
        mu_m = plain.act_inference(
            symmetry.mirror_obs(obs),
            symmetry.mirror_history(hist),
            model._wm_feature_act.apply(wm),
        )
        control_err = maxerr(mu_m, model._action_act.apply(mu))
    check("control: plain ActorCriticWMP is NOT equivariant", control_err > 1e-3,
          "max|d|=%.2e" % control_err)

    # AMPPPO interface + backward: act/evaluate/log_prob/entropy must work and
    # every SE parameter must receive a gradient.
    model.train()
    model.zero_grad()
    obs = torch.randn(4, 285, dtype=torch.float64)
    hist = torch.randn(4, 210, dtype=torch.float64)
    wm = torch.randn(4, 512, dtype=torch.float64)
    a = model.act(obs, hist, wm)
    logp = model.get_actions_log_prob(a)
    v = model.evaluate(obs, wm)
    ent = model.entropy
    mu = model.act_inference(obs, hist, wm)
    finite = all(torch.isfinite(x).all().item() for x in (a, logp, v, ent, mu))
    check("AMPPPO interface finite (act/logp/value/entropy/mu)", finite,
          "shapes=%s" % ([tuple(x.shape) for x in (a, logp, v, ent, mu)],))
    std = model.action_std
    std_err = maxerr(std, model._std_act.apply(std))
    check("policy std is invariant under the joint permutation", std_err < 1e-12,
          "max|d|=%.2e" % std_err)
    loss = logp.mean() + v.mean() - 0.01 * ent.mean() + mu.square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    gnorm = sum(float(g.abs().sum()) for g in grads)
    check("backward reaches SE parameters", len(grads) > 0 and gnorm > 0.0,
          "params_with_grad=%d grad_l1=%.3e" % (len(grads), gnorm))

    # float32 is what the GPU trainer actually uses; catch NaNs/overflow early.
    model32 = build(ActorCriticWMPSE).float()
    model32.train()
    model32.zero_grad()
    obs32 = torch.randn(8, 285, dtype=torch.float32)
    hist32 = torch.randn(8, 210, dtype=torch.float32)
    wm32 = torch.randn(8, 512, dtype=torch.float32)
    mu32 = model32.act_inference(obs32, hist32, wm32)
    v32 = model32.evaluate(obs32, wm32)
    loss32 = mu32.square().mean() + v32.square().mean()
    loss32.backward()
    finite32 = all(torch.isfinite(x).all().item() for x in (mu32, v32, loss32))
    finite_grads = all(torch.isfinite(p.grad).all().item()
                       for p in model32.parameters() if p.grad is not None)
    check("float32 forward/backward finite", finite32 and finite_grads,
          "mu=%.3e v=%.3e loss=%.3e" % (mu32.abs().max(), v32.abs().max(), loss32))

    print("\n%d checks, %d failed" % (CHECKS[0], CHECKS[0] - CHECKS[1]))
    if CHECKS[0] != CHECKS[1]:
        raise SystemExit(1)
    print("T8c SE-POLICY: PASS")


if __name__ == "__main__":
    main()

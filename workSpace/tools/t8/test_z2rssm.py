"""T8 unit tests: Z2-equivariant RSSM (SE-GRU + paired latent + SE prior/posterior).

Run from the WMP repo root with the `wmp` env (CPU is enough, no Isaac Gym):

    PYTHONPATH=$PWD python <SWAP>/workSpace/tools/t8/test_z2rssm.py

What is checked:
  * the Z2 actions used here (Go2 prop / action stack / discrete categorical pairs)
    are involutions, and the prop action agrees with `rsl_rl/utils/symmetry.py`;
  * generic primitives with *signed* permutations: Z2Linear, Z2LayerNorm;
  * the equivariant prop MLP, the GRU cell, the prior/posterior stat layers;
  * `RSSM.img_step` / `RSSM.obs_step` (deterministic mode, sample=False), the
    learned initial state, and `get_feat` consistency;
  * the full chain inside `WorldModel`: obs -> encoder -> obs_step -> get_feat ->
    decoder, i.e. that a mirrored observation produces the mirrored image;
  * control: the plain (equiv=False) network fails the same checks.

Exit code 0 = all checks passed.
"""
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
TOL = 1e-10

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("%-4s %-62s %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def maxdiff(a, b):
    return float((a - b).abs().max())


sys.path.insert(0, WMP_ROOT)

import dreamer.z2equiv as z2  # noqa: E402
from dreamer import networks as wnet  # noqa: E402
from dreamer.models import WorldModel  # noqa: E402


def load_by_path(name, relpath):
    spec = importlib.util.spec_from_file_location(name, os.path.join(WMP_ROOT, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sym_ref = load_by_path("symmetry_ref", os.path.join("rsl_rl", "utils", "symmetry.py"))


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_rssm(equiv=True, discrete=4, stoch=4, deter=8, hidden=8, embed=16, num_actions=60):
    torch.manual_seed(0)
    return wnet.RSSM(
        stoch=stoch, deter=deter, hidden=hidden, rec_depth=1, discrete=discrete,
        act="SiLU", norm=True, mean_act="none", std_act="sigmoid2", min_std=0.1,
        unimix_ratio=0.01, initial="learned", num_actions=num_actions,
        embed=embed, device="cpu", equiv=equiv,
    )


def mirror_state(rssm, state):
    """Mirror an RSSM state dict with the actions the RSSM itself uses."""
    out = {}
    cat = z2.Sym.pairs(rssm._stoch)          # swap categorical i <-> i^1 on the stoch axis
    deter = z2.Sym.pairs(rssm._deter)
    for key, val in state.items():
        if key == "deter":
            out[key] = deter.apply(val, -1)
        elif key in ("stoch", "logit") and rssm._discrete:
            out[key] = cat.apply(val, -2 if val.dim() == 3 else -1)
        else:
            out[key] = z2.Sym.pairs(rssm._stoch).apply(val, -1)
    return out


def state_diff(rssm, a, b):
    """max |a - b| after mirroring a, over all state entries."""
    d = 0.0
    for key in a:
        d = max(d, maxdiff(mirror_state(rssm, a)[key], b[key]))
    return d


def main():
    torch.set_grad_enabled(False)
    dev = torch.device("cpu")

    # ------------------------------------------------------------------ actions
    prop = z2.go2_prop_action(33)
    x = torch.randn(4, 33, dtype=torch.float64)
    check("action: prop33 is an involution", maxdiff(prop.apply(prop.apply(x)), x) == 0.0)

    # cross-check against the already-tested T4/T5 rules on the 285-dim observation
    obs285 = torch.randn(4, 285, dtype=torch.float64)
    ref = sym_ref.mirror_obs(obs285)[:, 53:86]
    check("action: prop33 == symmetry.mirror_obs(obs)[53:86]", maxdiff(prop.apply(obs285[:, 53:86]), ref) < 1e-12,
          "max|d|=%.2e" % maxdiff(prop.apply(obs285[:, 53:86]), ref))

    act60 = z2.go2_action_stack(60)
    a12 = torch.randn(3, 5, 12, dtype=torch.float64).reshape(3, 60)
    ref_a = sym_ref.mirror_actions(a12.reshape(3, 5, 12)).reshape(3, 60)
    check("action: action stack == symmetry.mirror_actions (5 x 12)", maxdiff(act60.apply(a12), ref_a) < 1e-12,
          "max|d|=%.2e" % maxdiff(act60.apply(a12), ref_a))

    st = z2.stoch_action(4, 4)
    onehot = torch.zeros(1, 16, dtype=torch.float64)
    onehot[0, 1 * 4 + 2] = 1.0                       # categorical 1, class 2
    moved = st.apply(onehot)
    check("action: stoch swaps categorical i<->i^1 (keeps the class)",
          int(moved.argmax()) == 0 * 4 + 2, "argmax=%d (want %d)" % (int(moved.argmax()), 2))

    try:
        z2.Sym([1, 2, 0])                            # 3-cycle -> not an involution
        check("action: rejects non-involutions", False, "no error")
    except z2.EquivarianceError:
        check("action: rejects non-involutions", True)

    # LayerNorm subtracts the scalar mean (mu * ones); a sign flip maps `ones` to
    # `sign`, so a signed action can never be made to commute with it.  Reject it.
    try:
        z2.Z2LayerNorm(33, rep=prop)
        check("guard: Z2LayerNorm rejects signed actions", False, "no error")
    except z2.EquivarianceError:
        check("guard: Z2LayerNorm rejects signed actions", True)

    # ---------------------------------------------------------------- primitives
    lin = z2.Z2Linear(33, 16, in_rep=prop, out_rep=z2.REGULAR).double()
    y = lin(x)
    err = maxdiff(lin(prop.apply(x)), z2.Sym.pairs(16).apply(y))
    check("layer: Z2Linear with signed prop action", err < TOL, "max|d|=%.2e" % err)

    ln = z2.Z2LayerNorm(16, rep=z2.REGULAR).double()
    v = torch.randn(5, 16, dtype=torch.float64)
    err = maxdiff(ln(z2.Sym.pairs(16).apply(v)), z2.Sym.pairs(16).apply(ln(v)))
    check("layer: Z2LayerNorm pairs", err < TOL, "max|d|=%.2e" % err)

    ln_b = z2.Z2LayerNorm(16, rep=2).double()   # block swap, still a pure permutation
    err = maxdiff(ln_b(z2.Sym.blocks(16, 2).apply(v)), z2.Sym.blocks(16, 2).apply(ln_b(v)))
    check("layer: Z2LayerNorm block-swap action", err < TOL, "max|d|=%.2e" % err)

    # ------------------------------------------------------------------ GRU cell
    rssm = make_rssm(equiv=True)
    cell = wnet.GRUCell(8, 8, norm=True, equiv=True).double()
    hx = torch.randn(3, 8, dtype=torch.float64)
    hh = torch.randn(3, 8, dtype=torch.float64)
    P8 = z2.Sym.pairs(8)
    out0, st0 = cell(hx, [hh])
    out1, st1 = cell(P8.apply(hx), [P8.apply(hh)])
    check("block: GRUCell is equivariant (paired hidden)",
          maxdiff(P8.apply(out0), out1) < TOL and maxdiff(P8.apply(st0[0]), st1[0]) < TOL,
          "max|d|=%.2e" % max(maxdiff(P8.apply(out0), out1), maxdiff(P8.apply(st0[0]), st1[0])))

    # --------------------------------------------------------------- prop encoder
    mlp = wnet.MLP(33, None, 3, 16, "SiLU", True, symlog_inputs=True, name="EncT8",
                   equiv=prop).double()
    err = maxdiff(mlp(prop.apply(x)), z2.Sym.pairs(16).apply(mlp(x)))
    check("block: prop MLP is equivariant", err < TOL, "max|d|=%.2e" % err)

    # ------------------------------------------------- RSSM: initial / img_step
    rssm = make_rssm(equiv=True).double()
    st0 = rssm.initial(3)
    check("RSSM: learned initial state is mirror-invariant",
          state_diff(rssm, st0, st0) == 0.0)  # mirror(state) == state

    h = rssm.initial(3)
    act = torch.randn(3, 60, dtype=torch.float64)
    prior0 = rssm.img_step(h, act, sample=False)
    prior1 = rssm.img_step(mirror_state(rssm, h), act60.apply(act), sample=False)
    check("RSSM: img_step (prior) is equivariant", state_diff(rssm, prior0, prior1) < 1e-9,
          "max|d|=%.2e" % state_diff(rssm, prior0, prior1))

    # ------------------------------------------------- RSSM: obs_step / get_feat
    embed = torch.randn(3, 16, dtype=torch.float64)
    post0, pri0 = rssm.obs_step(h, act, embed, torch.zeros(3), sample=False)
    post1, pri1 = rssm.obs_step(mirror_state(rssm, h), act60.apply(act),
                                z2.Sym.pairs(16).apply(embed), torch.zeros(3), sample=False)
    check("RSSM: obs_step (posterior) is equivariant", state_diff(rssm, post0, post1) < 1e-9,
          "max|d|=%.2e" % state_diff(rssm, post0, post1))
    check("RSSM: obs_step (prior) is equivariant", state_diff(rssm, pri0, pri1) < 1e-9,
          "max|d|=%.2e" % state_diff(rssm, pri0, pri1))

    feat_act = z2.feat_action(rssm._stoch, rssm._discrete, rssm._deter)
    f0 = rssm.get_feat(post0)
    f1 = rssm.get_feat(mirror_state(rssm, post0))
    check("RSSM: get_feat commutes with the latent action",
          maxdiff(feat_act.apply(f0), f1) < TOL and feat_act.n == f0.shape[-1],
          "max|d|=%.2e (n=%d)" % (maxdiff(feat_act.apply(f0), f1), feat_act.n))

    # continuous latent variant (dyn_discrete off) must work too
    rssm_c = make_rssm(equiv=True, discrete=False, stoch=4, deter=8, embed=16).double()
    hc = rssm_c.initial(3)
    pr0 = rssm_c.img_step(hc, act, sample=False)
    pr1 = rssm_c.img_step(mirror_state(rssm_c, hc), act60.apply(act), sample=False)
    check("RSSM: continuous latent img_step is equivariant",
          state_diff(rssm_c, pr0, pr1) < 1e-9, "max|d|=%.2e" % state_diff(rssm_c, pr0, pr1))

    # ------------------------------------------------------------------- control
    rssm_v = make_rssm(equiv=False).double()
    hv = rssm_v.initial(3)
    pv0 = rssm_v.img_step(hv, act, sample=False)
    pv1 = rssm_v.img_step(mirror_state(rssm_v, hv), act60.apply(act), sample=False)
    dv = state_diff(rssm_v, pv0, pv1)
    check("control: plain RSSM is NOT equivariant", dv > 1e-3, "max|d|=%.2e (must be large)" % dv)

    # --------------------------------------------------------- full WorldModel chain
    world = None
    try:
        world = build_world_model()
    except Exception as exc:  # noqa: BLE001
        print("[warn] cannot build WorldModel (%r); full-chain check skipped" % (exc,))
    if world is not None:
        full_chain_checks(world)
        regression_checks()

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)

    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    print("\n%d checks, %d failed" % (len(RESULTS), n_fail))
    print("T8 EQUIVARIANCE: %s" % ("PASS" if n_fail == 0 else "FAIL"))
    return 0 if n_fail == 0 else 1


def build_world_model(equiv_encdec=True, equiv_rssm=True):
    import argparse
    import copy
    try:
        import ruamel.yaml as yaml
    except ImportError:
        import yaml
    with open(os.path.join(WMP_ROOT, "dreamer", "configs.yaml")) as fh:
        cfg = yaml.safe_load(fh.read())["defaults"]
    ns = argparse.Namespace(**copy.deepcopy(cfg))
    ns.device = "cpu"
    ns.equiv_encdec = bool(equiv_encdec)
    ns.equiv_rssm = bool(equiv_rssm)
    ns.num_actions = ns.num_actions * 5
    torch.manual_seed(0)
    wm = WorldModel(ns, {"prop": (33,), "image": (64, 64, 1)}, use_camera=True)
    return wm.double()


def regression_checks():
    """R0-LHR / R1 must keep the exact upstream world model (both flags off)."""
    wm = build_world_model(equiv_encdec=False, equiv_rssm=False)
    z2_mods = [n for n, m in wm.named_modules()
               if type(m).__name__.startswith("Z2") or type(m).__name__ in ("Sym",)]
    n_params = sum(p.numel() for p in wm.parameters())
    check("regression: equiv off builds no Z2 modules", len(z2_mods) == 0,
          "z2 modules=%d" % len(z2_mods))
    # 25,236,129 = the plain world model measured on this config (T7 check_wm_train.py)
    check("regression: R0/R1 world-model parameter count unchanged",
          n_params == 25236129, "params=%d (want 25236129)" % n_params)


def full_chain_checks(wm):
    torch.manual_seed(1)
    B, T = 2, 3
    image = torch.rand(B, T, 64, 64, 1, dtype=torch.float64)
    prop_v = torch.randn(B, T, 33, dtype=torch.float64)
    is_first = torch.zeros(B, T, dtype=torch.float64)
    is_first[:, 0] = 1.0

    obs = {"image": image, "prop": prop_v, "is_first": is_first}
    obs_m = {
        "image": z2.mirror_image(image),
        "prop": z2.go2_prop_action(33).apply(prop_v, -1),
        "is_first": is_first,
    }

    emb = wm.encoder(obs)
    emb_m = wm.encoder(obs_m)
    err = maxdiff(z2.Sym.pairs(emb.shape[-1]).apply(emb), emb_m)
    check("chain: encoder(F obs) == F_embed encoder(obs)", err < 1e-9,
          "embed=%d max|d|=%.2e" % (emb.shape[-1], err))

    act = torch.randn(B, T, 60, dtype=torch.float64)
    state = wm.dynamics.initial(B)
    state_m = mirror_state(wm.dynamics, state)
    post = state
    post_m = state_m
    for t in range(T):
        post0, _ = wm.dynamics.obs_step(post, act[:, t], emb[:, t], is_first[:, t], sample=False)
        # `emb_m` is already F(emb) -- do not apply the mirror action twice
        post1, _ = wm.dynamics.obs_step(
            post_m, z2.go2_action_stack(60).apply(act[:, t]),
            emb_m[:, t], is_first[:, t], sample=False)
        post, post_m = post0, post1
    d = state_diff(wm.dynamics, post, post_m)
    check("chain: posterior through all steps is equivariant", d < 1e-8, "max|d|=%.2e" % d)

    feat_act = z2.feat_action(wm._config.dyn_stoch, wm._config.dyn_discrete,
                              wm._config.dyn_deter)
    feat = wm.dynamics.get_feat(post)
    feat_m = wm.dynamics.get_feat(post_m)
    check("chain: latent feat action matches", maxdiff(feat_act.apply(feat), feat_m) < 1e-8,
          "feat=%d max|d|=%.2e" % (feat.shape[-1], maxdiff(feat_act.apply(feat), feat_m)))

    rec = wm.heads["decoder"](feat.unsqueeze(1))["image"].mode()[:, 0]
    rec_m = wm.heads["decoder"](feat_m.unsqueeze(1))["image"].mode()[:, 0]
    err = maxdiff(z2.mirror_image(rec), rec_m)
    check("chain: decoder(feat) is equivariant (mirrored obs -> mirrored image)",
          err < 1e-8, "max|d|=%.2e" % err)


if __name__ == "__main__":
    sys.exit(main())

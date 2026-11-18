"""CPU unit tests for the stage-4 mirror rules / SymLoss (no Isaac Gym, no GPU needed).

Run on the lab machine:
  WMP_ROOT=/home/ubuntu/B4_2025/SWAP/WMP python /tmp/test_symloss.py
"""
import importlib.util
import os
import sys

import torch
import torch.nn as nn

WMP_ROOT = os.environ.get("WMP_ROOT", "/home/ubuntu/B4_2025/SWAP/WMP")
SYM_PATH = os.path.join(WMP_ROOT, "rsl_rl", "utils", "symmetry.py")
spec = importlib.util.spec_from_file_location("stage4_symmetry", SYM_PATH)
sym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sym)

FAILS = []


def check(name, ok, detail=""):
    print(("[PASS] " if ok else "[FAIL] ") + name + ("  " + str(detail) if detail else ""))
    if not ok:
        FAILS.append(name)


def main():
    torch.manual_seed(0)
    print("=== 1) involution F(F(x)) = x ===")
    obs = torch.randn(4, 285)
    check("mirror_obs involution", torch.allclose(sym.mirror_obs(sym.mirror_obs(obs)), obs))
    critic = torch.randn(4, 285)
    check("mirror_critic_obs involution",
          torch.allclose(sym.mirror_critic_obs(sym.mirror_critic_obs(critic)), critic))
    hist = torch.randn(4, 210)
    check("mirror_history involution", torch.allclose(sym.mirror_history(sym.mirror_history(hist)), hist))
    hist3 = torch.randn(4, 5, 42)
    check("mirror_history (B,5,42) involution",
          torch.allclose(sym.mirror_history(sym.mirror_history(hist3)), hist3))
    act = torch.randn(4, 12)
    check("mirror_actions involution", torch.allclose(sym.mirror_actions(sym.mirror_actions(act)), act))

    print("\n=== 2) mirror rules (signs / joint permutation) ===")
    o = torch.zeros(1, 285)
    o[0, 50:53] = torch.tensor([1.0, 2.0, 3.0])    # lin vel
    o[0, 53:56] = torch.tensor([1.0, 2.0, 3.0])    # ang vel
    o[0, 56:59] = torch.tensor([1.0, 2.0, 3.0])    # gravity
    o[0, 59:62] = torch.tensor([1.0, 2.0, 3.0])    # command
    o[0, 62:74] = torch.arange(12.0)               # dof pos
    o[0, 86:98] = torch.arange(12.0)               # actions
    m = sym.mirror_obs(o)
    check("lin_vel (vx,-vy,vz)", torch.allclose(m[0, 50:53], torch.tensor([1.0, -2.0, 3.0])), m[0, 50:53].tolist())
    check("ang_vel (-wx,wy,-wz)", torch.allclose(m[0, 53:56], torch.tensor([-1.0, 2.0, -3.0])), m[0, 53:56].tolist())
    check("gravity (gx,-gy,gz)", torch.allclose(m[0, 56:59], torch.tensor([1.0, -2.0, 3.0])), m[0, 56:59].tolist())
    check("command (vx,-vy,-wz)", torch.allclose(m[0, 59:62], torch.tensor([1.0, -2.0, -3.0])), m[0, 59:62].tolist())
    expected = torch.tensor([-3.0, 4.0, 5.0, 0.0, 1.0, 2.0, -9.0, 10.0, 11.0, -6.0, 7.0, 8.0])
    check("joints perm [3,4,5,0,1,2,9,10,11,6,7,8] + hip negate",
          torch.allclose(m[0, 62:74], expected), m[0, 62:74].tolist())
    check("actions same rule", torch.allclose(m[0, 86:98], expected), m[0, 86:98].tolist())

    hh = torch.zeros(1, 285)
    hh[0, 98:285] = torch.arange(187.0)
    hm = sym.mirror_heightmap(hh[:, 98:285])
    hm2 = hm.reshape(1, 17, 11)[0]
    check("heightmap y-flip (row 0 reversed)",
          torch.allclose(hm2[0], torch.arange(187.0).reshape(17, 11)[0].flip(0)))

    h42 = torch.zeros(1, 5, 42)
    h42[0, 0, 0:3] = torch.tensor([1.0, 2.0, 3.0])
    h42[0, 0, 3:6] = torch.tensor([1.0, 2.0, 3.0])
    h42[0, 0, 6:18] = torch.arange(12.0)
    hm42 = sym.mirror_history(h42)
    check("history ang_vel (-wx,wy,-wz)", torch.allclose(hm42[0, 0, 0:3], torch.tensor([-1.0, 2.0, -3.0])))
    check("history gravity (gx,-gy,gz)", torch.allclose(hm42[0, 0, 3:6], torch.tensor([1.0, -2.0, 3.0])))
    check("history dof_pos joint rule", torch.allclose(hm42[0, 0, 6:18], expected))

    print("\n=== 3) SymLoss values (plan: symmetric ~0 / asymmetric > 0) ===")
    z = torch.zeros(3, 12)
    check("L_sym(0,0) == 0", float(sym.symloss_actor(z, z)) == 0.0)
    one = torch.ones(3, 12)
    loss_one = float(sym.symloss_actor(one, one))
    check("L_sym(ones,ones) > 0", loss_one > 0.0, loss_one)
    check("sym_error(ones,ones) > 0", float(sym.sym_error_actor(one, one)) > 0.0)
    check("sym_error(0,0) == 0", float(sym.sym_error_actor(z, z)) == 0.0)

    print("\n=== 4) gradient flows to the actor ===")
    net = nn.Sequential(nn.Linear(70, 64), nn.ELU(), nn.Linear(64, 12))
    zz = torch.randn(8, 70)
    zz_m = torch.randn(8, 70)
    mu = net(zz)
    mu_m = net(zz_m)
    check("mirror_actions differentiable", sym.mirror_actions(mu).requires_grad)
    loss = sym.symloss_actor(mu_m, mu)
    loss.backward()
    grads = [p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
             for p in net.parameters()]
    check("all actor params get finite non-zero grad", all(grads), grads)

    print()
    if FAILS:
        print("RESULT: FAIL (%d): %s" % (len(FAILS), FAILS))
        return 1
    print("RESULT: ALL SYMLOSS / MIRROR CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

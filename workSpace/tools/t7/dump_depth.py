"""T7 evidence dump: real Go2 depth frames from the fixed-LHR training terrain.

Rolls out the `go2_amp_lhr` task (camera on, 10 deg LHR terrain, same generator as
R0-LHR/R1) with small random actions and saves every camera frame it sees.  The
frames are exactly what the world model consumes (`infos["depth"]`, already
normalised by `LeggedRobot.normalize_depth_image`), so `check_recon.py` can
measure the auto-encoder reconstruction error on real data.

Run from the WMP repo root with the `wmp` env:

    OUT_DIR=../workSpace/runs/T7 STEPS=80 NUM_ENVS=64 \
      python ../workSpace/tools/t7/dump_depth.py
"""
import json
import math
import os
import sys

WMP_ROOT = os.environ.get("WMP_ROOT", os.getcwd())
if not os.path.isdir(os.path.join(WMP_ROOT, "legged_gym")):
    sys.exit("[dump_depth] run from the WMP repo root, or set WMP_ROOT to it")
sys.path.insert(0, WMP_ROOT)
os.chdir(WMP_ROOT)

import isaacgym  # noqa: E402  (must precede torch)

import numpy.typing as npt  # noqa: E402

if not hasattr(npt, "NDArray"):
    class _AnyPlaceholder:
        def __getitem__(self, item):
            return self

    npt.NDArray = _AnyPlaceholder()

from legged_gym.envs import *  # noqa: E402,F401,F403
from legged_gym.utils import get_args, task_registry  # noqa: E402

import legged_gym.envs.base.legged_robot as _legged_robot_module  # noqa: E402
from legged_gym.utils.lhr_terrain import LHRTerrain  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

OUT_DIR = os.environ.get("OUT_DIR", "../workSpace/runs/T7")
STEPS = int(os.environ.get("STEPS", "80"))
NUM_ENVS = int(os.environ.get("NUM_ENVS", "64"))
LHR_TILT_DEG = float(os.environ.get("LHR_TILT_DEG", "10.0"))
ACTION_SCALE = float(os.environ.get("ACTION_SCALE", "0.15"))


def main():
    args = get_args()
    args.task = os.environ.get("TASK", "go2_amp_lhr")
    args.num_envs = NUM_ENVS
    args.headless = True
    args.rl_device = args.sim_device
    sys.argv = [os.path.join(WMP_ROOT, "legged_gym/scripts/train.py")]

    env_cfg, _ = task_registry.get_cfgs(name=args.task)
    n = args.num_envs
    limit = math.ceil(n * sum(env_cfg.terrain.terrain_proportions[:9]))
    if env_cfg.depth.camera_num_envs > limit:
        env_cfg.depth.camera_num_envs = limit
    if env_cfg.depth.camera_num_envs > n:
        env_cfg.depth.camera_num_envs = n

    LHRTerrain.LHR_TILT_DEG = LHR_TILT_DEG
    LHRTerrain.MIRROR = False
    LHRTerrain.FIXED_DIFFICULTY = None
    LHRTerrain.TERRAIN_SEED = int(os.environ.get("TERRAIN_SEED", "1"))
    _legged_robot_module.Terrain = LHRTerrain

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    print("[dump_depth] num_envs=%d camera_num_envs=%d depth_index=%d terrain=%s"
          % (env.num_envs, env.cfg.depth.camera_num_envs, len(env.depth_index),
             type(env.terrain).__name__), flush=True)
    print("[dump_depth] depth resized=%r update_interval=%d"
          % (tuple(env.cfg.depth.resized), env.cfg.depth.update_interval), flush=True)

    frames = []
    with torch.no_grad():
        for step in range(STEPS * env.cfg.depth.update_interval):
            actions = torch.randn(env.num_envs, env.num_actions, device=env.device) * ACTION_SCALE
            if step % 7 == 0:
                actions = torch.zeros_like(actions)
            # WMP's LeggedRobot.step returns 7 values (obs, priv, rew, dones,
            # infos, reset_env_ids, terminal_amp_states).
            _, _, _, _, infos, _, _ = env.step(actions)
            depth = infos.get("depth")
            if depth is not None:
                frames.append(depth.detach().to("cpu", torch.float32).clone())
    if not frames:
        raise RuntimeError("no depth frames collected -- is use_camera on?")

    data = torch.stack(frames).numpy()  # (N, E, H, W)
    n_frames, n_envs, h, w = data.shape
    flat = data.reshape(-1, h, w, 1)

    os.makedirs(os.path.join(WMP_ROOT, OUT_DIR), exist_ok=True)
    npy = os.path.join(WMP_ROOT, OUT_DIR, "depth_samples.npy")
    np.save(npy, flat.astype(np.float32))
    manifest = {
        "task": args.task,
        "lhr_tilt_deg": LHR_TILT_DEG,
        "num_envs": int(env.num_envs),
        "camera_num_envs": int(env.cfg.depth.camera_num_envs),
        "steps": int(STEPS),
        "update_interval": int(env.cfg.depth.update_interval),
        "frames": int(n_frames),
        "samples": int(flat.shape[0]),
        "shape": [int(h), int(w), 1],
        "min": float(flat.min()),
        "max": float(flat.max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "file": os.path.abspath(npy),
    }
    with open(os.path.join(WMP_ROOT, OUT_DIR, "depth_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("[dump_depth] PASS %s" % json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()

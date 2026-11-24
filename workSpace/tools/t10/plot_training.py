#!/usr/bin/env python3
"""Plot WMP training curves from a TensorBoard event file.

Usage:
  python workSpace/tools/t10/plot_training.py \
    --event WMP/logs/go2_lhr_example/R2/events.out.tfevents.* \
    --out Materials/SWAP-lite/T8b/training_curves_r2_10k.png \
    --title "R2 10k (partial)"
"""
import argparse
import glob
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def series(ea, tag):
    if tag not in ea.Tags().get("scalars", []):
        return [], []
    ev = ea.Scalars(tag)
    return [e.step for e in ev], [e.value for e in ev]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="training curves")
    args = ap.parse_args()

    hits = sorted(glob.glob(args.event))
    if not hits:
        raise SystemExit("no event file: %s" % args.event)
    ea = EventAccumulator(hits[-1], size_guidance={"scalars": 0})
    ea.Reload()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0][0]
    x, y = series(ea, "Train/mean_reward")
    if x:
        ax.plot(x, y, color="#2b6cb0", label="mean reward")
        ax.set_ylabel("reward", color="#2b6cb0")
        ax.tick_params(axis="y", labelcolor="#2b6cb0")
    ax2 = ax.twinx()
    x2, y2 = series(ea, "Train/mean_episode_length")
    if x2:
        ax2.plot(x2, y2, color="#dd6b20", alpha=0.8, label="episode length")
        ax2.set_ylabel("episode length", color="#dd6b20")
        ax2.tick_params(axis="y", labelcolor="#dd6b20")
    ax.set_title("Policy reward / episode length")
    ax.grid(alpha=0.25)

    ax = axes[0][1]
    x, y = series(ea, "Episode/terrain_level")
    if x:
        ax.plot(x, y, color="#2f855a")
    ax.set_title("Terrain curriculum level")
    ax.set_ylabel("terrain level")
    ax.grid(alpha=0.25)

    ax = axes[1][0]
    for tag, color in (("World_model/model_loss", "#2b6cb0"),
                       ("World_model/image_loss", "#dd6b20"),
                       ("DepthPredictor/loss", "#805ad5")):
        x, y = series(ea, tag)
        if x:
            ax.plot(x, y, label=tag.split("/")[-1], color=color)
    ax.set_yscale("log")
    ax.set_title("World-model / depth loss (log)")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)

    ax = axes[1][1]
    x, y = series(ea, "Perf/total_fps")
    if x:
        ax.plot(x, y, color="#4a5568")
    ax.set_title("Training throughput")
    ax.set_ylabel("steps / s")
    ax.grid(alpha=0.25)

    for row in axes:
        for a in row:
            a.set_xlabel("iteration")
    fig.suptitle(args.title)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("[plot] %s" % out)


if __name__ == "__main__":
    sys.exit(main())

"""Extension E2b: is moving-magnet MMD on Leduc chaotic?

Run the paper's setting (alpha = 1, eta = 0.1, eta_tilde = 0.05) from the uniform
policy, and again from the uniform policy with a random perturbation of size 1e-10
in the logits. If the dynamics are chaotic, the two runs end far apart even though
they start numerically indistinguishable — which would make the exact Leduc curve
in the paper irreproducible in principle.

A second run divides all Q-values by max|payoff| (13 in Leduc, 2 in Kuhn), i.e.
plays the game with payoffs normalised to [-1, 1], as the paper did for its
normal-form games (App. F), to test whether the authors may have done the same.

Usage:  python -m experiments.ext_sensitivity [--iters 100000]
"""

import argparse

import numpy as np

from mmd.mmd import MMD
from mmd.tree import FlatGame

from .common import GAMES, eval_points, save

SEEDS = [0, 1, 2]
EPS = 1e-10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--games", nargs="*", default=["Kuhn Poker", "Leduc Poker"])
    args = ap.parse_args()

    points = eval_points(args.iters, 60, log=True)
    out = {}
    for name in args.games:
        fg = FlatGame(GAMES[name])
        runs = {"unperturbed": None}
        runs.update({f"perturbed (seed {s})": s for s in SEEDS})
        runs["payoffs normalised to [-1, 1]"] = "normalised"
        out[name] = {}
        for label, seed in runs.items():
            if seed == "normalised":
                scale = fg.max_abs_util
                m = MMD(fg, eta=0.1, alpha=1.0, magnet_lr=0.05,
                        q_fn=lambda pol, r, v: fg.q_values(pol, r, v) / scale)
            else:
                m = MMD(fg, eta=0.1, alpha=1.0, magnet_lr=0.05)
            if isinstance(seed, int):
                rng = np.random.default_rng(seed)
                m.log_policy = fg.segment_log_softmax(m.log_policy + EPS * rng.standard_normal(fg.num_slots))
            xs, ys = [], []
            for t in range(1, args.iters + 1):
                m.step()
                if t in points:
                    xs.append(t); ys.append(float(m.exploitability()))
            out[name][label] = (xs, ys)
            print(f"{name:14s} {label:30s} final {ys[-1]:.2e}", flush=True)
        save("ext_sensitivity.json", out)


if __name__ == "__main__":
    main()

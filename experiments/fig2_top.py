"""Reproduce Figure 2 (top) / Figure 20: behavioural-form MMD with constant
hyperparameters (eta = alpha / 10, uniform magnet), exploitability of the last
iterate over 50,000 iterations, alpha in {0.5, 0.2, 0.1, 0.05}.

Usage:  python -m experiments.fig2_top [--iters 50000]
"""

import argparse

from mmd.mmd import MMD
from mmd.tree import FlatGame

from .common import GAMES, eval_points, run, save

ALPHAS = [0.5, 0.2, 0.1, 0.05]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50_000)
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    args = ap.parse_args()

    points = eval_points(args.iters, 100)
    out = {}
    for name in args.games:
        print(name, flush=True)
        fg = FlatGame(GAMES[name])
        out[name] = {}
        for alpha in ALPHAS:
            algo = MMD(fg, eta=alpha / 10, alpha=alpha)
            out[name][str(alpha)] = run(algo, args.iters, points, f"alpha={alpha}")
        save("fig2_top.json", out)   # save after every game


if __name__ == "__main__":
    main()

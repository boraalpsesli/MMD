"""Extension E1: moving-magnet sensitivity on Leduc Poker.

The paper uses alpha = 1, eta = 0.1, magnet step eta_tilde = 0.05 for every game
(Appendix H.5). With those values our Leduc run oscillates around 1e-2 instead
of converging (Fig. 2 bottom). Here we sweep eta and eta_tilde to see whether
the paper's setting sits near the edge of a stable region.

Usage:  python -m experiments.ext_moving_magnet [--iters 100000]
"""

import argparse
import itertools

from mmd.mmd import MMD
from mmd.tree import FlatGame

from .common import GAMES, eval_points, run, save

ETAS = [0.05, 0.1, 0.2, 0.5]
MAGNET_LRS = [0.01, 0.02, 0.05, 0.1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--game", default="Leduc Poker")
    args = ap.parse_args()

    fg = FlatGame(GAMES[args.game])
    points = eval_points(args.iters, 60, log=True)
    out = {}
    for eta, lr in itertools.product(ETAS, MAGNET_LRS):
        algo = MMD(fg, eta=eta, alpha=1.0, magnet_lr=lr)
        out[f"{eta}|{lr}"] = run(algo, args.iters, points, f"eta={eta} eta_tilde={lr}")
        save(f"ext_moving_magnet_{fg.game.get_type().short_name}.json", out)


if __name__ == "__main__":
    main()

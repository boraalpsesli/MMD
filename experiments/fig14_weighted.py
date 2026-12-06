"""Reproduce Figure 14: unweighted vs reach-probability-weighted MMD vs CFR.

Weighted MMD multiplies the stepsize at h_i by the player's own probability of
reaching h_i:
    pi_{t+1}(h_i) ∝ (pi_t(h_i) e^{P(h_i) eta_t q(h_i)})^{1/(1 + P(h_i) eta_t alpha_t)}
Schedules eta_t = c_eta / sqrt(t), alpha_t = c_alpha / sqrt(t) from Appendix H.3.

Usage:  python -m experiments.fig14_weighted [--iters 100000]
"""

import argparse

from baselines.cfr import CFR
from mmd.mmd import MMD, inv_sqrt
from mmd.tree import FlatGame

from .common import GAMES, eval_points, load, run, save
from .fig2_bottom import ANNEALING as UNWEIGHTED

WEIGHTED = {
    "Kuhn Poker": (2.0, 2.0),
    "2x2 Abrupt Dark Hex": (1.0, 1.0),
    "4-Sided Liar's Dice": (100.0, 2.0),
    "Leduc Poker": (500.0, 10.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    args = ap.parse_args()

    points = eval_points(args.iters, 60, log=True)
    try:   # reuse the identical unweighted-MMD and CFR runs from Figure 2 (bottom)
        prev = load("fig2_bottom.json")
    except FileNotFoundError:
        prev = {}
    out = {}
    for name in args.games:
        print(name, flush=True)
        fg = FlatGame(GAMES[name])
        out[name] = {}
        if name in prev and args.iters == 100_000:
            out[name]["MMD (unweighted)"] = prev[name]["MMD (Annealing Temperature)"]
            out[name]["CFR"] = prev[name]["CFR"]
        else:
            ce, ca = UNWEIGHTED[name]
            out[name]["MMD (unweighted)"] = run(
                MMD(fg, eta=inv_sqrt(ce), alpha=inv_sqrt(ca)), args.iters, points, "MMD (unweighted)")
            out[name]["CFR"] = run(CFR(fg), args.iters, points, "CFR")
        ce, ca = WEIGHTED[name]
        out[name]["MMD (weighted)"] = run(
            MMD(fg, eta=inv_sqrt(ce), alpha=inv_sqrt(ca), weighted=True),
            args.iters, points, "MMD (weighted)")
        save("fig14_weighted.json", out)


if __name__ == "__main__":
    main()

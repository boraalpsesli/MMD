"""Reproduce Figure 2 (bottom) / Figure 16: MMD as a Nash-equilibrium solver.

* MMD (annealing temperature): unweighted MMD, eta_t = c_eta/sqrt(t),
  alpha_t = c_alpha/sqrt(t), uniform magnet; constants from Appendix H.3.
* MMD (moving magnet): alpha = 1, eta = 0.1, magnet update
  rho_{t+1} ∝ rho_t^(1-0.05) pi_{t+1}^0.05  (Appendix H.5).
* CFR (simultaneous updates; our vectorised implementation, checked against
  OpenSpiel's Python CFR). This matches the paper's CFR curve.
* CFR (alternating) and CFR+: OpenSpiel C++ solvers. Alternating-update CFR
  is ~10-20x stronger than the paper's CFR curve; kept as an extra reference.
All CFR variants report exploitability of the *average* policy.

Usage:  python -m experiments.fig2_bottom [--iters 100000]
"""

import argparse

import pyspiel

from baselines.cfr import CFR
from mmd.mmd import MMD, inv_sqrt
from mmd.tree import FlatGame

from .common import GAMES, eval_points, load, run, save

# Appendix H.3, unweighted MMD:  (c_eta, c_alpha)
ANNEALING = {
    "Kuhn Poker": (1.0, 1.0),
    "2x2 Abrupt Dark Hex": (1.0, 1.0),
    "4-Sided Liar's Dice": (2.0, 1.0),
    "Leduc Poker": (1.0, 5.0),
}


class OpenSpielCFR:
    """Wraps OpenSpiel's C++ CFR / CFR+; exploitability of the *average* policy."""

    def __init__(self, game, plus):
        self.game = game
        self.solver = pyspiel.CFRPlusSolver(game) if plus else pyspiel.CFRSolver(game)

    def step(self):
        self.solver.evaluate_and_update_policy()

    def exploitability(self):
        return pyspiel.exploitability(self.game, self.solver.average_policy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    ap.add_argument("--algos", nargs="*", default=None,
                    help="only rerun these algorithms, keeping the rest of results/fig2_bottom.json")
    args = ap.parse_args()

    points = eval_points(args.iters, 60, log=True)
    out = load("fig2_bottom.json") if args.algos else {}
    for name in args.games:
        print(name, flush=True)
        fg = FlatGame(GAMES[name])
        c_eta, c_alpha = ANNEALING[name]
        algos = {
            "MMD (Annealing Temperature)": MMD(fg, eta=inv_sqrt(c_eta), alpha=inv_sqrt(c_alpha)),
            "MMD (Moving Magnet)": MMD(fg, eta=0.1, alpha=1.0, magnet_lr=0.05),
            "CFR": CFR(fg),
            "CFR (alternating)": OpenSpielCFR(fg.game, plus=False),
            "CFR+": OpenSpielCFR(fg.game, plus=True),
        }
        out.setdefault(name, {})
        for label, algo in algos.items():
            if args.algos is None or label in args.algos:
                out[name][label] = run(algo, args.iters, points, label)
        save("fig2_bottom.json", out)


if __name__ == "__main__":
    main()

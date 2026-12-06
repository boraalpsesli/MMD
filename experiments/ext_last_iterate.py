"""Extension E3: last-iterate vs average-iterate convergence.

The paper's headline argument for MMD is that its *current* policy converges
("last-iterate convergence"), whereas CFR's guarantee is for the *average*
policy. Figure 2 only plots CFR's average policy. Here we also measure the
exploitability of CFR's and CFR+'s current policy and compare all of them
with MMD's current policy.

Usage:  python -m experiments.ext_last_iterate [--iters 100000]
"""

import argparse

from baselines.cfr import CFR
from mmd.mmd import MMD, inv_sqrt
from mmd.tree import FlatGame

from .common import GAMES, eval_points, save
from .fig2_bottom import ANNEALING


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--games", nargs="*", default=list(GAMES))
    args = ap.parse_args()

    points = eval_points(args.iters, 60, log=True)
    out = {}
    for name in args.games:
        print(name, flush=True)
        fg = FlatGame(GAMES[name])
        ce, ca = ANNEALING[name]
        mmd = MMD(fg, eta=inv_sqrt(ce), alpha=inv_sqrt(ca))
        cfr, cfrp = CFR(fg), CFR(fg, plus=True)
        curves = {k: ([], []) for k in ["MMD (Annealing) – current",
                                         "CFR – average", "CFR – current",
                                         "CFR+ – average", "CFR+ – current"]}
        for t in range(1, args.iters + 1):
            mmd.step(); cfr.step(); cfrp.step()
            if t in points:
                vals = {"MMD (Annealing) – current": fg.exploitability(mmd.policy),
                        "CFR – average": cfr.exploitability(),
                        "CFR – current": fg.exploitability(cfr.policy),
                        "CFR+ – average": cfrp.exploitability(),
                        "CFR+ – current": fg.exploitability(cfrp.policy)}
                for k, v in vals.items():
                    curves[k][0].append(t); curves[k][1].append(float(v))
        for k, (_, ys) in curves.items():
            print(f"  {k:30s} final {ys[-1]:.2e}", flush=True)
        out[name] = curves
        save("ext_last_iterate.json", out)


if __name__ == "__main__":
    main()

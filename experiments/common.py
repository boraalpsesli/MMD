import json
import os
import time

import numpy as np

GAMES = {
    "Kuhn Poker": "kuhn_poker",
    "2x2 Abrupt Dark Hex": "dark_hex(num_rows=2,num_cols=2,gameversion=adh)",
    "4-Sided Liar's Dice": "liars_dice(numdice=1,dice_sides=4)",
    "Leduc Poker": "leduc_poker",
}

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def eval_points(n_iters, n_points=100, log=False):
    """Iterations at which exploitability is measured (always includes 1 and n_iters)."""
    if log:
        pts = np.unique(np.geomspace(1, n_iters, n_points).astype(int))
    else:
        pts = np.unique(np.linspace(1, n_iters, n_points).astype(int))
    return set(pts.tolist())


def run(algorithm, n_iters, points, label=""):
    """algorithm: object with .step() and .exploitability(). Returns (iters, expl)."""
    xs, ys = [], []
    t0 = time.time()
    for t in range(1, n_iters + 1):
        algorithm.step()
        if t in points:
            xs.append(t)
            ys.append(float(algorithm.exploitability()))
    print(f"  {label:45s} final expl {ys[-1]:.3e}  ({time.time() - t0:.0f}s)", flush=True)
    return xs, ys


def save(name, data):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(data, f)


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)

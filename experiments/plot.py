"""Make the figures from results/*.json.   Usage:  python -m experiments.plot"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import GAMES, load

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
ALPHA_COLORS = {"0.5": "#1b9e77", "0.2": "#d95f02", "0.1": "#7570b3", "0.05": "#e7298a"}
NASH_COLORS = {"MMD (Annealing Temperature)": "#1f77b4", "MMD (Moving Magnet)": "#2ca02c",
               "CFR": "#d62728", "CFR (alternating)": "#bbbbbb", "CFR+": "#000000"}


def panel_row(data, colors, label_fmt, logx, fname, title):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, game in zip(axes, GAMES):
        if game not in data:
            ax.set_visible(False)
            continue
        for key, (xs, ys) in data[game].items():
            ax.plot(xs, ys, color=colors.get(key), label=label_fmt(key), lw=1.6)
        ax.set_yscale("log")
        if logx:
            ax.set_xscale("log")
        ax.set_title(game)
        ax.set_xlabel("Iterations")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Exploitability")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig)
    print("wrote", fname)


W_COLORS = {"MMD (unweighted)": "#1f77b4", "MMD (weighted)": "#ff7f0e", "CFR": "#d62728"}
LI_COLORS = {"MMD (Annealing) – current": "#1f77b4", "CFR – average": "#d62728",
             "CFR – current": "#f4a6a6", "CFR+ – average": "#000000", "CFR+ – current": "#999999"}


def moving_magnet_sweep():
    import numpy as np
    d = load("ext_moving_magnet_leduc_poker.json")
    etas = sorted({float(k.split("|")[0]) for k in d})
    lrs = sorted({float(k.split("|")[1]) for k in d})
    fig, axes = plt.subplots(1, len(etas), figsize=(4 * len(etas), 3.6), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, e in zip(np.atleast_1d(axes), etas):
        for i, lr in enumerate(lrs):
            key = f"{e:g}|{lr:g}"
            if key in d:
                xs, ys = d[key]
                ax.plot(xs, ys, color=cmap(i / max(1, len(lrs) - 1)), lw=1.5,
                        label=f"η̃ = {lr:g}" + (" (paper)" if (e, lr) == (0.1, 0.05) else ""))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both")
        ax.set_title(f"η = {e:g}" + (" (paper)" if e == 0.1 else "")); ax.set_xlabel("Iterations")
    np.atleast_1d(axes)[0].set_ylabel("Exploitability")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Moving-magnet MMD on Leduc Poker (α = 1): sweep of stepsize η and magnet speed η̃")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "ext_moving_magnet.png"), dpi=150)
    plt.close(fig)
    print("wrote ext_moving_magnet.png")


def main():
    try:
        panel_row(load("fig2_top.json"), ALPHA_COLORS, lambda k: f"α = {k}", False,
                  "fig2_top.png", "Behavioural-form MMD, constant η = α/10, uniform magnet")
    except FileNotFoundError:
        print("no fig2_top.json yet")
    try:
        panel_row(load("fig2_bottom.json"), NASH_COLORS, lambda k: k, True,
                  "fig2_bottom.png", "MMD as a Nash equilibrium solver vs CFR / CFR+")
    except FileNotFoundError:
        print("no fig2_bottom.json yet")
    for name, colors, title, fname in [
            ("fig14_weighted.json", W_COLORS, "Unweighted vs reach-weighted MMD vs CFR", "fig14_weighted.png"),
            ("ext_last_iterate.json", LI_COLORS, "Current (last-iterate) vs average policy", "ext_last_iterate.png")]:
        try:
            panel_row(load(name), colors, lambda k: k, True, fname, title)
        except FileNotFoundError:
            print("no", name, "yet")
    try:
        moving_magnet_sweep()
    except FileNotFoundError:
        print("no moving-magnet sweep yet")


if __name__ == "__main__":
    main()

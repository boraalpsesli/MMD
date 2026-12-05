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


if __name__ == "__main__":
    main()

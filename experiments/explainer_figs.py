"""Figures and the worked example for the "Method explained" section of the report.

Everything here is on tiny normal-form games, where MMD's update (paper eq. 12)
is a one-liner:   pi <- softmax( (log pi + alpha*eta*log rho + eta*q) / (1 + alpha*eta) )

Usage:  python -m experiments.explainer_figs
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
RES = os.path.join(os.path.dirname(__file__), "..", "results")

RPS = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], float)      # row player's payoff
BIASED_PENNIES = np.array([[3, -1], [-1, 1]], float)               # unique Nash: both play Heads w.p. 1/3


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def mmd_step(x, y, A, eta, alpha, rho_x=None, rho_y=None):
    """One simultaneous MMD step in a zero-sum matrix game (x maximises x^T A y)."""
    rho_x = np.full_like(x, 1 / len(x)) if rho_x is None else rho_x
    rho_y = np.full_like(y, 1 / len(y)) if rho_y is None else rho_y
    qx, qy = A @ y, -A.T @ x
    x_new = softmax((np.log(x) + alpha * eta * np.log(rho_x) + eta * qx) / (1 + alpha * eta))
    y_new = softmax((np.log(y) + alpha * eta * np.log(rho_y) + eta * qy) / (1 + alpha * eta))
    return x_new, y_new


def simplex_xy(p):
    """Barycentric (3 probabilities) -> 2D point in an equilateral triangle."""
    corners = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    return p @ corners


def fig_rps_cycling():
    """Mirror descent (alpha=0) orbits the Nash equilibrium; MMD spirals into it."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    start_x, start_y = np.array([0.7, 0.2, 0.1]), np.array([0.2, 0.2, 0.6])
    settings = [("Mirror descent (α = 0)", 0.0, None),
                ("MMD, fixed uniform magnet (α = 0.3)", 0.3, None),
                ("MMD, moving magnet (α = 1, η̃ = 0.05)", 1.0, 0.05)]
    for ax, (title, alpha, lr) in zip(axes, settings):
        x, y = start_x.copy(), start_y.copy()
        rx, ry = np.full(3, 1 / 3), np.full(3, 1 / 3)
        pts = [x]
        for _ in range(3000):
            x, y = mmd_step(x, y, RPS, 0.05, alpha, rx, ry)
            if lr:
                rx = softmax((1 - lr) * np.log(rx) + lr * np.log(x))
                ry = softmax((1 - lr) * np.log(ry) + lr * np.log(y))
            pts.append(x)
        xy = simplex_xy(np.array(pts))
        tri = simplex_xy(np.eye(3))
        ax.fill(tri[:, 0], tri[:, 1], color="#f4f4f4", ec="#999")
        ax.plot(xy[:, 0], xy[:, 1], lw=1.0, color="#1f77b4")
        ax.plot(*xy[0], "o", color="#2ca02c", label="start")
        ax.plot(*xy[-1], "o", color="#d62728", label="after 3000 steps")
        ax.plot(*simplex_xy(np.full(3, 1 / 3)), "k*", ms=12, label="Nash (1/3, 1/3, 1/3)")
        for p, name in zip(tri, ["Rock", "Paper", "Scissors"]):
            ax.annotate(name, p, textcoords="offset points",
                        xytext=(0, -14 if p[1] == 0 else 6), ha="center")
        ax.set_title(title, fontsize=11)
        ax.set_aspect("equal"); ax.axis("off")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Row player's strategy in Rock–Paper–Scissors, both players learning (η = 0.05)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "explain_rps.png"), dpi=150)
    plt.close(fig)


def solve_qre(A, alpha):
    """MMD with the largest stepsize Theorem 3.4 allows. The divergence to the QRE
    shrinks by 1/(1 + eta*alpha) per step, so we run ~40/(eta*alpha) steps
    (a factor e^-40 in the divergence)."""
    x, y = np.full(A.shape[0], 1 / A.shape[0]), np.full(A.shape[1], 1 / A.shape[1])
    eta = alpha / np.abs(A).max() ** 2
    for _ in range(int(40 / (eta * alpha)) + 100):
        x, y = mmd_step(x, y, A, eta, alpha)
    return x, y


def exploitability(A, x, y):
    return 0.5 * ((A @ y).max() - (x @ A).min())


def fig_qre_path():
    """How the alpha-QRE moves from uniform (large alpha) to Nash (alpha -> 0)."""
    alphas = np.geomspace(0.05, 20, 30)
    px, expl = [], []
    for a in alphas:
        x, y = solve_qre(BIASED_PENNIES, a)
        px.append(x[0]); expl.append(exploitability(BIASED_PENNIES, x, y))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].semilogx(alphas, px, color="#1f77b4", lw=2)
    axes[0].axhline(1 / 3, ls="--", color="k", lw=1, label="Nash: P(Heads) = 1/3")
    axes[0].axhline(1 / 2, ls=":", color="#888", lw=1, label="uniform: P(Heads) = 1/2")
    axes[0].set_xlabel("temperature α"); axes[0].set_ylabel("Row player's P(Heads) at the α-QRE")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("The α-QRE moves from (near) uniform to Nash")
    axes[1].loglog(alphas, expl, color="#d62728", lw=2)
    axes[1].set_xlabel("temperature α"); axes[1].set_ylabel("exploitability of the α-QRE")
    axes[1].set_title("…so smaller α ⇒ less exploitable")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Biased matching pennies  A = [[3, −1], [−1, 1]]")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "explain_qre_path.png"), dpi=150)
    plt.close(fig)


def fig_three_ways_to_nash():
    """Fixed magnet stops at the QRE; annealing and a moving magnet reach Nash."""
    A, T = BIASED_PENNIES, 4000
    runs = {
        "fixed α = 0.5, uniform magnet": dict(alpha=lambda t: 0.5, eta=lambda t: 0.05, lr=None),
        "annealing α_t = 2/√t, η_t = 1/√t": dict(alpha=lambda t: 2 / np.sqrt(t), eta=lambda t: 1 / np.sqrt(t), lr=None),
        "moving magnet α = 1, η = 0.1, η̃ = 0.05": dict(alpha=lambda t: 1.0, eta=lambda t: 0.1, lr=0.05),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (name, cfg), col in zip(runs.items(), ["#ff7f0e", "#1f77b4", "#2ca02c"]):
        x, y = np.array([0.5, 0.5]), np.array([0.5, 0.5])
        rx, ry = x.copy(), y.copy()
        ph, ex = [], []
        for t in range(1, T + 1):
            x, y = mmd_step(x, y, A, cfg["eta"](t), cfg["alpha"](t), rx, ry)
            if cfg["lr"]:
                rx = softmax((1 - cfg["lr"]) * np.log(rx) + cfg["lr"] * np.log(x))
                ry = softmax((1 - cfg["lr"]) * np.log(ry) + cfg["lr"] * np.log(y))
            ph.append(x[0]); ex.append(exploitability(A, x, y))
        axes[0].plot(ph, color=col, label=name)
        axes[1].loglog(np.arange(1, T + 1), ex, color=col)
    axes[0].axhline(1 / 3, ls="--", color="k", lw=1, label="Nash")
    axes[0].set_xlabel("iteration"); axes[0].set_ylabel("Row player's P(Heads)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("iteration"); axes[1].set_ylabel("exploitability")
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Three ways to use MMD (biased matching pennies)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "explain_three_ways.png"), dpi=150)
    plt.close(fig)


def worked_example():
    """One MMD step in biased matching pennies, every intermediate number saved."""
    A = BIASED_PENNIES
    x, y = np.array([0.5, 0.5]), np.array([0.8, 0.2])
    eta, alpha = 0.5, 1.0
    q = A @ y
    logits = (np.log(x) + alpha * eta * np.log([0.5, 0.5]) + eta * q) / (1 + alpha * eta)
    new = softmax(logits)
    ex = dict(A=A.tolist(), x=x.tolist(), y=y.tolist(), eta=eta, alpha=alpha,
              q=q.tolist(), logits=logits.tolist(), x_new=new.tolist())
    with open(os.path.join(RES, "worked_example.json"), "w") as f:
        json.dump(ex, f, indent=1)
    print(json.dumps(ex, indent=1))


def main():
    os.makedirs(FIG, exist_ok=True)
    fig_rps_cycling()
    fig_qre_path()
    fig_three_ways_to_nash()
    worked_example()
    print("wrote explainer figures")


if __name__ == "__main__":
    main()

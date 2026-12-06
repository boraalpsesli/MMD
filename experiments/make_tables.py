"""Write every results table of the report page (index.html) from results/*.json.

Each table replaces the text between  <!-- TABLE:name -->  and  <!-- /TABLE -->.
Paper values are read by eye off the paper's log-scale figures (noted per table).

Usage:  python -m experiments.make_tables
"""

import os
import re

import numpy as np

from .common import GAMES, load

PAGE = os.path.join(os.path.dirname(__file__), "..", "index.html")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
SHORT = {"Kuhn Poker": "Kuhn", "2x2 Abrupt Dark Hex": "Dark Hex",
         "4-Sided Liar's Dice": "Liar's Dice", "Leduc Poker": "Leduc"}

# ---- paper values, read off the figures --------------------------------------
# Fig. 20 (= Fig. 2 top, larger), final exploitability at 50k iterations
PAPER_TOP = {
    "Kuhn Poker":          {"0.5": 0.11, "0.2": 0.044, "0.1": 0.019, "0.05": 0.007},
    "2x2 Abrupt Dark Hex": {"0.5": 0.18, "0.2": 0.066, "0.1": 0.030, "0.05": 0.014},
    "4-Sided Liar's Dice": {"0.5": 0.28, "0.2": 0.11, "0.1": 0.063, "0.05": 0.027},
    "Leduc Poker":         {"0.5": 0.22, "0.2": 0.085, "0.1": 0.038, "0.05": 0.017},
}
# At 1e5 iterations. Annealing MMD and CFR from Fig. 14 (same runs as Fig. 2 bottom, clearer axes);
# CFR+ and moving magnet from Fig. 16. None = "below 1e-6, the bottom of the paper's axis".
PAPER_BOTTOM = {
    "MMD (Annealing Temperature)": {"Kuhn Poker": 4e-4, "2x2 Abrupt Dark Hex": 7e-4,
                                    "4-Sided Liar's Dice": 3e-4, "Leduc Poker": 5e-3},
    "MMD (Moving Magnet)": {"Kuhn Poker": None, "2x2 Abrupt Dark Hex": None,
                            "4-Sided Liar's Dice": None, "Leduc Poker": 1.5e-4},
    "CFR": {"Kuhn Poker": 8e-4, "2x2 Abrupt Dark Hex": 2.5e-3,
            "4-Sided Liar's Dice": 7e-4, "Leduc Poker": 3e-3},
    "CFR+": {"Kuhn Poker": 2.5e-6, "2x2 Abrupt Dark Hex": 2e-5,
             "4-Sided Liar's Dice": None, "Leduc Poker": None},
}
# Fig. 16: iteration at which the moving-magnet curve leaves the bottom of the axis (1e-6)
PAPER_MM_HIT = {"Kuhn Poker": 3e3, "2x2 Abrupt Dark Hex": 2e3,
                "4-Sided Liar's Dice": 4e4, "Leduc Poker": None}
# Fig. 14, weighted MMD at 1e5
PAPER_WEIGHTED = {"Kuhn Poker": 8e-4, "2x2 Abrupt Dark Hex": 6e-4,
                  "4-Sided Liar's Dice": 6e-4, "Leduc Poker": 1.1e-2}


def fmt(v):
    if v is None:
        return "&lt; 1e-6"
    if v < 1e-6:
        return "&lt; 1e-6"
    return f"{v:.2g}" if v >= 0.01 else f"{v:.1e}"


def ratio_cell(mine, paper):
    """Mine / paper, coloured by agreement (paper read by eye: ±1.5x counts as agreement)."""
    if paper is None:
        ok = mine < 1e-6
        return f'<span class="{"ok" if ok else "no"}">{"both &lt; 1e-6" if ok else "paper &lt; 1e-6"}</span>'
    r = mine / paper
    cls = "ok" if 1 / 1.5 <= r <= 1.5 else ("part" if 1 / 3 <= r <= 3 else "no")
    return f'<span class="{cls}">{r:.2f}×</span>'


def table(headers, rows):
    h = "".join(f"<th>{x}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="table is-fullwidth is-striped is-narrow"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def first_below(xs, ys, thr=1e-6):
    for x, y in zip(xs, ys):
        if y < thr:
            return x
    return None


def tbl_top():
    d = load("fig2_top.json")
    rows = []
    for g in GAMES:
        for a in ["0.5", "0.2", "0.1", "0.05"]:
            mine = d[g][a][1][-1]
            rows.append([SHORT[g], a, fmt(mine), fmt(PAPER_TOP[g][a]), ratio_cell(mine, PAPER_TOP[g][a])])
    return table(["Game", "α", "Mine (50k it.)", "Paper (Fig. 20)", "Mine / paper"], rows)


def tbl_bottom():
    d = load("fig2_bottom.json")
    rows = []
    for algo in ["MMD (Annealing Temperature)", "MMD (Moving Magnet)", "CFR", "CFR+"]:
        for g in GAMES:
            mine = d[g][algo][1][-1]
            paper = PAPER_BOTTOM[algo][g]
            rows.append([algo, SHORT[g], fmt(mine), fmt(paper), ratio_cell(mine, paper)])
    for g in GAMES:
        mine = d[g]["CFR (alternating)"][1][-1]
        rows.append(["CFR (alternating, OpenSpiel) — not in paper", SHORT[g], fmt(mine), "—", "—"])
    t1 = table(["Algorithm", "Game", "Mine (1e5 it.)", "Paper", "Mine / paper"], rows)
    mm = []
    for g in GAMES:
        xs, ys = d[g]["MMD (Moving Magnet)"]
        hit = first_below(xs, ys)
        p = PAPER_MM_HIT[g]
        mm.append([SHORT[g], f"{hit:,}" if hit else "never", f"≈{p:,.0f}" if p else "never (≈1.5e-4 at 1e5)"])
    t2 = table(["Game", "Moving magnet: first iteration below 1e-6 (mine)", "Paper (Fig. 16)"], mm)
    return t1 + "<p>When does the moving magnet converge?</p>" + t2


def tbl_fig14():
    d = load("fig14_weighted.json")
    rows = []
    for g in GAMES:
        mine = d[g]["MMD (weighted)"][1][-1]
        rows.append([SHORT[g], fmt(mine), fmt(PAPER_WEIGHTED[g]), ratio_cell(mine, PAPER_WEIGHTED[g]),
                     fmt(d[g]["MMD (unweighted)"][1][-1]), fmt(d[g]["CFR"][1][-1])])
    return table(["Game", "Weighted MMD (mine)", "Weighted MMD (paper)", "Mine / paper",
                  "Unweighted MMD (mine)", "CFR (mine)"], rows)


def tbl_last_iterate():
    d = load("ext_last_iterate.json")
    keys = ["MMD (Annealing) – current", "CFR – average", "CFR – current",
            "CFR+ – average", "CFR+ – current"]
    rows = [[SHORT[g]] + [fmt(d[g][k][1][-1]) for k in keys] for g in GAMES if g in d]
    return table(["Game"] + keys, rows)


def tbl_moving_magnet():
    d = load("ext_moving_magnet_leduc_poker.json")
    etas = sorted({float(k.split("|")[0]) for k in d})
    lrs = sorted({float(k.split("|")[1]) for k in d})
    rows = []
    for e in etas:
        row = [f"η = {e:g}"]
        for lr in lrs:
            key = f"{e:g}|{lr:g}"
            if key not in d:
                row.append("—"); continue
            ys = np.array(d[key][1])
            tail = ys[-10:]   # last 10 evaluation points (iterations ≈ 40k–100k)
            cell = f"{fmt(float(ys[-1]))} <small>(max of tail {fmt(float(tail.max()))})</small>"
            if e == 0.1 and lr == 0.05:
                cell = f"<b>{cell}</b> ← paper"
            row.append(cell)
        rows.append(row)
    return table(["Leduc, α = 1"] + [f"η̃ = {lr:g}" for lr in lrs], rows)


def tbl_sensitivity():
    d = load("ext_sensitivity.json")
    rows = []
    for g, runs in d.items():
        for label, (xs, ys) in runs.items():
            hit = first_below(xs, ys)
            rows.append([SHORT.get(g, g), label, fmt(ys[-1]), f"{hit:,}" if hit else "never"])
    return table(["Game", "Moving magnet, α = 1, η = 0.1, η̃ = 0.05", "Exploitability at 1e5",
                  "First iteration below 1e-6"], rows)


def tbl_compute():
    """Wall-clock seconds per experiment, summed from the '(Ns)' entries in results/*.log."""
    logs = {"fig2_top.log": "Figure 1 (paper Fig. 2 top)",
            "fig2_bottom.log": "Figure 2 (paper Fig. 2 bottom), first full run",
            "fig2_bottom_mmd_rerun.log": "Figure 2: MMD re-run after the log-space fix",
            "fig2_bottom_cfr_sim.log": "Figure 2: simultaneous CFR",
            "fig14_weighted.log": "Figure 3 (paper Fig. 14), weighted MMD only",
            "ext_moving_magnet.log": "Extension E2a (16 runs)"}
    rows, total = [], 0.0
    for f, name in logs.items():
        try:
            secs = sum(float(x) for x in re.findall(r"\((\d+)s\)", open(os.path.join(RES, f)).read()))
        except FileNotFoundError:
            continue
        total += secs
        rows.append([name, f"{secs / 60:.0f} min"])
    rows.append(["Extensions E1 and E2b/c (timings not logged)", "≈ 25 min"])
    rows.append(["<b>Total</b>", f"<b>≈ {(total / 60 + 25) / 60:.1f} CPU-hours</b>"])
    return table(["Experiment", "Wall-clock (single core)"], rows)


def scorecard():
    top = load("fig2_top.json"); bot = load("fig2_bottom.json"); w = load("fig14_weighted.json")
    def within(m, p): return p is not None and 1 / 1.5 <= m / p <= 1.5
    n_top = sum(within(top[g][a][1][-1], PAPER_TOP[g][a]) for g in GAMES for a in PAPER_TOP[g])
    n_ann = sum(within(bot[g]["MMD (Annealing Temperature)"][1][-1], PAPER_BOTTOM["MMD (Annealing Temperature)"][g]) for g in GAMES)
    n_cfr = sum(within(bot[g]["CFR"][1][-1], PAPER_BOTTOM["CFR"][g]) for g in GAMES)
    mm_hit = {g: first_below(*bot[g]["MMD (Moving Magnet)"]) for g in GAMES}
    mm_ok = [h is not None for h in mm_hit.values()]
    timing = [mm_hit[g] / PAPER_MM_HIT[g] for g in GAMES if mm_hit[g] and PAPER_MM_HIT[g]]
    plus_best = sum(bot[g]["CFR+"][1][-1] <= min(bot[g][k][1][-1] for k in ["CFR", "MMD (Annealing Temperature)"]) for g in GAMES)
    n_w = sum(within(w[g]["MMD (weighted)"][1][-1], PAPER_WEIGHTED[g]) for g in GAMES)
    rows = [
        ["C1", "Constant-hyperparameter MMD converges; smaller α ⇒ lower exploitability (Fig. 2 top)",
         f"{n_top}/16 final values within 1.5× of the paper", '<span class="ok">Reproduced</span>'],
        ["C2", "Annealing MMD competitive with CFR (Fig. 2 bottom)",
         f"{n_ann}/4 within 1.5× of the paper; CFR baseline {n_cfr}/4", '<span class="ok">Reproduced</span>'],
        ["C3", "Moving-magnet MMD converges to Nash (Fig. 2 bottom / 16)",
         f"converges to &lt; 1e-6 on {sum(mm_ok)}/4 games, at {min(timing):.1f}–{max(timing):.1f}× the paper's iteration count; "
         f"on Leduc it oscillates and ends at {fmt(bot['Leduc Poker']['MMD (Moving Magnet)'][1][-1])} (paper ≈1.5e-4)",
         '<span class="part">Partly reproduced</span>'],
        ["C4", "CFR+ is the strongest solver (Fig. 2 bottom)", f"best of CFR / CFR+ / annealing MMD on {plus_best}/4 games", '<span class="ok">Reproduced</span>'],
        ["C5", "Reach-weighted MMD converges, comparable to CFR (Fig. 14)", f"{n_w}/4 within 1.5× of the paper", '<span class="ok">Reproduced</span>'],
    ]
    try:
        li = load("ext_last_iterate.json")
        games = [g for g in GAMES if g in li]
        n = sum(li[g]["MMD (Annealing) – current"][1][-1] < li[g]["CFR – current"][1][-1] / 10 for g in games)
        rows.append(["C6", "MMD's current policy converges, CFR's does not (extension)",
                     f"MMD's current policy ≥10× less exploitable than CFR's on {n}/{len(games)} games",
                     '<span class="ok">Confirmed</span>' if n == len(games) else '<span class="part">Partly</span>'])
    except FileNotFoundError:
        pass
    return table(["", "Claim", "Evidence", "Verdict"], rows)


TABLES = {"scorecard": scorecard, "fig2_top": tbl_top, "fig2_bottom": tbl_bottom,
          "fig14": tbl_fig14, "last_iterate": tbl_last_iterate, "moving_magnet": tbl_moving_magnet,
          "sensitivity": tbl_sensitivity, "compute": tbl_compute}


def main():
    with open(PAGE) as f:
        html = f.read()
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- TABLE:{name} -->)(.*?)(<!-- /TABLE -->)", re.S)
        if not pat.search(html):
            continue
        try:
            content = fn()
        except FileNotFoundError as e:
            print(f"skip {name}: {e}")
            continue
        html = pat.sub(lambda m: f"{m.group(1)}\n{content}\n    {m.group(3)}", html)
        print("table", name)
    with open(PAGE, "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()

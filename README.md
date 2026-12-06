# Reproducing Magnetic Mirror Descent (MMD)

Reproduction of **Sokota et al., "A Unified Approach to Reinforcement Learning, Quantal Response
Equilibria, and Two-Player Zero-Sum Games", ICLR 2023** — the tabular extensive-form game results
(Figure 2 / Figures 16 and 20) on Kuhn Poker, 2x2 Abrupt Dark Hex, 4-Sided Liar's Dice and Leduc Poker.

CMP5103 semester project.

## Setup

Linux or macOS (on Windows use WSL — OpenSpiel has no native Windows build). Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python -m pytest tests -q                    # correctness tests (~5 s)
python -m experiments.fig2_top               # paper Fig. 2 top: fixed-alpha MMD (~5 min)
python -m experiments.fig2_bottom            # paper Fig. 2 bottom: annealing / moving magnet vs CFR, CFR+ (~1 h)
python -m experiments.fig14_weighted         # paper Fig. 14: reach-weighted MMD (~5 min)
python -m experiments.ext_last_iterate       # extension E1: current vs average policy (~15 min)
python -m experiments.ext_moving_magnet      # extension E2a: moving-magnet sweep on Leduc (~25 min)
python -m experiments.ext_sensitivity        # extensions E2b/E2c: perturbation and payoff-scale tests (~10 min)
python -m experiments.explainer_figs         # Figures A-C and the worked example on the report page (~10 s)
python -m experiments.plot                   # all result figures from results/*.json
python -m experiments.make_tables            # all tables in index.html from results/*.json
```

All algorithms are deterministic (full-feedback, exact game trees), so a single run per
configuration is exact; there is no seed variance. Everything runs on CPU.

## Report page

`index.html` (built from the Academic Project Page Template) is served by GitHub Pages from the
repository root: Settings → Pages → Deploy from a branch → `main` / `(root)`.

## Layout

| Path | What |
|---|---|
| `mmd/tree.py` | Game tree flattened into NumPy arrays: reach probabilities, values, Q-values, exploitability |
| `mmd/mmd.py` | Behavioural-form MMD: fixed, annealing, moving-magnet and reach-weighted variants |
| `mmd/sequence_form.py` | Sequence-form view of a game (not used by the experiments) |
| `baselines/cfr.py` | Simultaneous-update CFR / CFR+ on the same engine |
| `experiments/` | One script per figure / extension, plotting, table generation |
| `results/` | Raw numbers (JSON) and logs |
| `figures/` | Generated plots |
| `tests/` | Correctness tests |
| `index.html`, `static/` | Report page |

## Baselines and references

CFR (simultaneous updates, as in the paper) is implemented in `baselines/cfr.py` and tested against
OpenSpiel's Python CFR. OpenSpiel's C++ solvers (`pyspiel.CFRSolver`, `pyspiel.CFRPlusSolver`) provide
alternating-update CFR and CFR+;
exploitability is OpenSpiel's exact best-response computation (`pyspiel.exploitability`).

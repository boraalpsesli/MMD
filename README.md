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
python -m pytest tests -q                 # correctness tests (~5 s)
python -m experiments.fig2_top            # Figure 2 top: fixed-α MMD, 50k iterations (~30 min, CPU)
python -m experiments.fig2_bottom         # Figure 2 bottom: annealing / moving magnet vs CFR, CFR+ (~1-2 h, CPU)
python -m experiments.plot                # writes figures/*.png from results/*.json
```

All algorithms are deterministic (full-feedback, exact game trees), so a single run per
configuration is exact; there is no seed variance.

## Layout

| Path | What |
|---|---|
| `mmd/tree.py` | Game tree flattened into NumPy arrays: reach probabilities, values, Q-values, exploitability |
| `mmd/mmd.py` | Behavioural-form MMD: fixed, annealing, moving-magnet and reach-weighted variants |
| `mmd/sequence_form.py` | Sequence-form view of a game (for the sequence-form / QRE extension) |
| `experiments/` | One script per figure + plotting |
| `results/` | Raw numbers (JSON) and logs |
| `figures/` | Generated plots |
| `tests/` | Correctness tests |

## Baselines and references

CFR and CFR+ are OpenSpiel's C++ solvers (`pyspiel.CFRSolver`, `pyspiel.CFRPlusSolver`);
exploitability is OpenSpiel's exact best-response computation (`pyspiel.exploitability`).

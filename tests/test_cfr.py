import numpy as np
import pyspiel
import pytest
from open_spiel.python.algorithms import cfr as os_cfr
from open_spiel.python.algorithms import exploitability

from baselines.cfr import CFR


@pytest.mark.parametrize("plus", [False, True])
def test_matches_openspiel_simultaneous_cfr(plus):
    game = pyspiel.load_game("kuhn_poker")
    ref = os_cfr._CFRSolver(game, regret_matching_plus=plus, alternating_updates=False,
                            linear_averaging=plus)
    mine = CFR(game, plus=plus)
    for _ in range(200):
        ref.evaluate_and_update_policy()
        mine.step()
    e_ref = exploitability.exploitability(game, ref.average_policy())
    assert np.isclose(mine.exploitability(), e_ref, rtol=1e-9, atol=1e-12)

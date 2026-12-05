"""Correctness tests. Run with:  python -m pytest tests -q"""

import numpy as np
import pytest

from mmd.mmd import MMD
from mmd.tree import FlatGame

GAMES = ["kuhn_poker", "dark_hex(num_rows=2,num_cols=2,gameversion=adh)"]


def brute_force_q(fg, policy):
    """q(h_i, a) by explicit recursion over the OpenSpiel tree (slow, obviously correct)."""
    num = np.zeros(fg.num_slots)
    den = np.zeros(fg.num_slots)
    pol = fg.to_openspiel_dict(policy)

    def value(state):
        if state.is_terminal():
            return state.returns()[0]
        if state.is_chance_node():
            return sum(p * value(state.child(a)) for a, p in state.chance_outcomes())
        probs = dict(pol[state.information_state_string()])
        return sum(probs[a] * value(state.child(a)) for a in state.legal_actions())

    # r[i] = probability that chance and the opponent of player i reach this history
    def walk(state, r):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, p in state.chance_outcomes():
                walk(state.child(a), [r[0] * p, r[1] * p])
            return
        player = state.current_player()
        info = fg._infoset_index[state.information_state_string()]
        sign = 1 if player == 0 else -1
        probs = dict(pol[state.information_state_string()])
        for k, a in enumerate(fg.infoset_actions[info]):
            slot = fg.infoset_offset[info] + k
            num[slot] += r[player] * sign * value(state.child(a))
            den[slot] += r[player]
            nxt = list(r)
            nxt[1 - player] *= probs[a]
            walk(state.child(a), nxt)

    walk(fg.game.new_initial_state(), [1.0, 1.0])
    return num / den


@pytest.mark.parametrize("game", GAMES)
def test_q_values_match_brute_force(game):
    fg = FlatGame(game)
    rng = np.random.default_rng(0)
    policy = fg.segment_softmax(rng.normal(size=fg.num_slots))
    np.testing.assert_allclose(fg.q_values(policy), brute_force_q(fg, policy), atol=1e-12)


@pytest.mark.parametrize("game", GAMES)
def test_fixed_point_is_agent_qre(game):
    """With a uniform magnet, MMD's fixed point satisfies pi(h) = softmax(q(h)/alpha) (eq. 13)."""
    alpha = 0.5
    m = MMD(game, eta=alpha / 10, alpha=alpha)
    for _ in range(20000):
        m.step()
    q = m.g.q_values(m.policy)
    np.testing.assert_allclose(m.policy, m.g.segment_softmax(q / alpha), atol=1e-6)


def test_root_value_matches_openspiel():
    from open_spiel.python import policy as pl
    from open_spiel.python.algorithms import expected_game_score
    fg = FlatGame("leduc_poker")
    _, v = fg.evaluate(fg.uniform_policy())
    ref = expected_game_score.policy_value(
        fg.game.new_initial_state(), [pl.UniformRandomPolicy(fg.game)] * 2)
    assert abs(v[0] - ref[0]) < 1e-12


def test_history_counts_match_paper():
    """Paper (Sec. 4) reports 54/471/8176/9300 'non-terminal histories'; these are
    in fact decision + terminal histories (chance nodes excluded)."""
    expected = {"kuhn_poker": 54,
                "dark_hex(num_rows=2,num_cols=2,gameversion=adh)": 471,
                "liars_dice(numdice=1,dice_sides=4)": 8176,
                "leduc_poker": 9300}
    for game, n in expected.items():
        fg = FlatGame(game)
        chance_nodes = sum(int((lv["owner"] == 2).any()) and len(np.unique(lv["parent"][lv["owner"] == 2]))
                           for lv in fg.levels)
        assert fg.num_nodes - chance_nodes == n

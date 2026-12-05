"""Sequence-form representation of a two-player zero-sum extensive-form game.

We walk the OpenSpiel game tree once and record:

* for each player, every *infoset* (decision point the player cannot tell apart),
  the *sequence* leading to it (its "parent sequence") and the sequences
  created by each of its actions;
* a sparse payoff matrix ``A`` with A[s0, s1] = sum over terminal histories z
  whose last player-0 sequence is s0 and last player-1 sequence is s1 of
  chance_prob(z) * u_0(z).

With realization plans x (player 0) and y (player 1), the expected payoff of
player 0 is the bilinear form  x^T A y, and player 1 gets -x^T A y.

A *sequence* is identified with the pair (infoset, action). Sequence index 0 is
the empty sequence (the root, before the player has acted), with x[0] = 1.
"""

from dataclasses import dataclass, field

import numpy as np
import pyspiel
import scipy.sparse as sp


@dataclass
class Infoset:
    key: str              # OpenSpiel information_state_string
    parent_seq: int       # sequence index that leads to this infoset
    actions: list         # legal OpenSpiel action ids
    seqs: list            # sequence index for each action (same order)


@dataclass
class PlayerTree:
    infosets: list = field(default_factory=list)      # topological order
    index: dict = field(default_factory=dict)         # key -> position
    num_seqs: int = 1                                 # seq 0 = empty sequence
    children: dict = field(default_factory=dict)      # seq -> [infoset pos]

    def add_infoset(self, key, parent_seq, actions):
        if key in self.index:
            info = self.infosets[self.index[key]]
            assert info.parent_seq == parent_seq, "game must have perfect recall"
            return info
        seqs = list(range(self.num_seqs, self.num_seqs + len(actions)))
        self.num_seqs += len(actions)
        info = Infoset(key, parent_seq, list(actions), seqs)
        self.index[key] = len(self.infosets)
        self.children.setdefault(parent_seq, []).append(len(self.infosets))
        self.infosets.append(info)
        return info


class SequenceFormGame:
    """Sequence-form view of a two-player zero-sum OpenSpiel game."""

    def __init__(self, game):
        if isinstance(game, str):
            game = pyspiel.load_game(game)
        assert game.num_players() == 2
        assert game.get_type().utility == pyspiel.GameType.Utility.ZERO_SUM
        self.game = game
        self.trees = [PlayerTree(), PlayerTree()]
        self._entries = {}
        self._walk(game.new_initial_state(), 1.0, [0, 0])

        rows, cols, vals = [], [], []
        for (s0, s1), v in self._entries.items():
            rows.append(s0); cols.append(s1); vals.append(v)
        shape = (self.trees[0].num_seqs, self.trees[1].num_seqs)
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=shape)
        self.max_abs_payoff = float(np.max(np.abs(vals)))
        del self._entries

    def _walk(self, state, chance_prob, last_seq):
        if state.is_terminal():
            key = (last_seq[0], last_seq[1])
            self._entries[key] = self._entries.get(key, 0.0) + chance_prob * state.returns()[0]
            return
        if state.is_chance_node():
            for action, prob in state.chance_outcomes():
                self._walk(state.child(action), chance_prob * prob, last_seq)
            return
        p = state.current_player()
        info = self.trees[p].add_infoset(
            state.information_state_string(p), last_seq[p], state.legal_actions())
        for action, seq in zip(info.actions, info.seqs):
            new_last = list(last_seq)
            new_last[p] = seq
            self._walk(state.child(action), chance_prob, new_last)

    # ------------------------------------------------------------------
    # Conversions between behavioural policies and realization plans
    # ------------------------------------------------------------------
    def uniform_behavioural(self, player):
        """One probability vector per infoset, uniform over legal actions."""
        return [np.full(len(i.actions), 1.0 / len(i.actions)) for i in self.trees[player].infosets]

    def realization_plan(self, player, behavioural):
        """x[seq] = product of the player's own action probabilities along seq."""
        tree = self.trees[player]
        x = np.zeros(tree.num_seqs)
        x[0] = 1.0
        for info, probs in zip(tree.infosets, behavioural):   # top-down order
            x[info.seqs] = x[info.parent_seq] * probs
        return x

    def expected_value(self, x, y):
        """Expected payoff of player 0."""
        return float(x @ (self.A @ y))

    def to_tabular_policy(self, behavioural_pair):
        """Package both players' behavioural policies as an OpenSpiel TabularPolicy."""
        from open_spiel.python import policy as policy_lib
        pol = policy_lib.TabularPolicy(self.game)
        for player in (0, 1):
            for info, probs in zip(self.trees[player].infosets, behavioural_pair[player]):
                row = pol.policy_for_key(info.key)
                row[:] = 0.0
                row[info.actions] = probs
        return pol

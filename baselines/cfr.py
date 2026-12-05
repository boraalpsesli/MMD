"""Vectorised tabular CFR / CFR+ with *simultaneous* updates, on the same FlatGame
engine as MMD.

Why not just OpenSpiel's solvers? pyspiel.CFRSolver uses alternating updates,
which converge ~10-20x faster than the curves in the paper (Fig. 2 / Fig. 16).
OpenSpiel's Python CFR with alternating_updates=False reproduces the paper's CFR
curve but is too slow for Leduc at 1e5 iterations. This file is checked against
it in tests/test_cfr.py.

Counterfactual regret of slot (h, a):
    r(h, a) = w(h) * (q(h, a) - sum_b pi(h, b) q(h, b))
with w(h) the opponent-and-chance reach of h and q the conditional action value
(so w * q is the usual counterfactual value).
"""

import numpy as np

from mmd.tree import FlatGame


class CFR:
    def __init__(self, game, plus=False, linear_averaging=None):
        self.g = game if isinstance(game, FlatGame) else FlatGame(game)
        self.plus = plus
        self.linear = plus if linear_averaging is None else linear_averaging
        self.regret = np.zeros(self.g.num_slots)
        self.policy = self.g.uniform_policy()
        self.avg_num = np.zeros(self.g.num_slots)
        self.t = 0

    def _regret_matching(self):
        pos = np.maximum(self.regret, 0.0)
        tot = np.add.reduceat(pos, self.g.infoset_offset_arr)[self.g.slot_infoset]
        return np.where(tot > 0, pos / np.where(tot > 0, tot, 1.0), self.g.uniform_policy())

    def step(self):
        self.t += 1
        reach, value = self.g.evaluate(self.policy)
        q, w = self.g.q_values(self.policy, reach, value, return_weights=True)
        v = np.add.reduceat(self.policy * q, self.g.infoset_offset_arr)[self.g.slot_infoset]
        self.regret += w * (q - v)
        if self.plus:
            self.regret = np.maximum(self.regret, 0.0)
        own = self.g.own_reach(self.policy, reach)
        self.avg_num += (self.t if self.linear else 1.0) * own * self.policy
        self.policy = self._regret_matching()

    def average_policy(self):
        tot = np.add.reduceat(self.avg_num, self.g.infoset_offset_arr)[self.g.slot_infoset]
        return np.where(tot > 0, self.avg_num / np.where(tot > 0, tot, 1.0), self.g.uniform_policy())

    def exploitability(self):
        return self.g.exploitability(self.average_policy())

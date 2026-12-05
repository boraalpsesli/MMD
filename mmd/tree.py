"""Flattened, vectorised game tree for full-feedback tabular algorithms.

The OpenSpiel game tree is walked once and stored as NumPy arrays, so that one
iteration of MMD (reach probabilities, values, Q-values) is a few array
operations per tree depth instead of a Python recursion over ~10^4 histories.

Terminology
-----------
node     : a history (decision, chance or terminal)
edge     : (parent node, action) -> child node
infoset  : an information state h_i (OpenSpiel ``information_state_string``)
slot     : one (infoset, action) pair; a policy is a flat vector over slots,
           and the slots of one infoset are contiguous.
"""

import numpy as np
import pyspiel

CHANCE = 2  # "owner" id used for chance edges (players are 0 and 1)


class FlatGame:
    def __init__(self, game):
        if isinstance(game, str):
            game = pyspiel.load_game(game)
        assert game.num_players() == 2
        assert game.get_type().utility == pyspiel.GameType.Utility.ZERO_SUM
        self.game = game

        # infoset bookkeeping
        self.infoset_keys = []       # infoset id -> OpenSpiel key
        self.infoset_player = []     # infoset id -> 0/1
        self.infoset_actions = []    # infoset id -> list of OpenSpiel actions
        self.infoset_offset = []     # infoset id -> first slot index
        self._infoset_index = {}
        self.num_slots = 0

        # nodes / edges (filled by _build)
        node_depth, node_util = [], []
        e_parent, e_child, e_owner, e_slot, e_chance = [], [], [], [], []
        e_depth = []

        stack = [(game.new_initial_state(), -1, None, 0)]
        # iterative DFS; each item = (state, parent node, edge info, depth)
        while stack:
            state, parent, edge, depth = stack.pop()
            node = len(node_depth)
            node_depth.append(depth)
            node_util.append(state.returns()[0] if state.is_terminal() else 0.0)
            if parent >= 0:
                owner, slot, cprob = edge
                e_parent.append(parent); e_child.append(node)
                e_owner.append(owner); e_slot.append(slot); e_chance.append(cprob)
                e_depth.append(depth - 1)
            if state.is_terminal():
                continue
            if state.is_chance_node():
                for a, p in state.chance_outcomes():
                    stack.append((state.child(a), node, (CHANCE, -1, p), depth + 1))
                continue
            player = state.current_player()
            info = self._get_infoset(state.information_state_string(player),
                                     player, state.legal_actions())
            off = self.infoset_offset[info]
            for k, a in enumerate(self.infoset_actions[info]):
                stack.append((state.child(a), node, (player, off + k, 1.0), depth + 1))

        self.num_nodes = len(node_depth)
        self.num_infosets = len(self.infoset_keys)
        self.node_util = np.asarray(node_util)
        self.terminal_mask = np.zeros(self.num_nodes, bool)
        self.terminal_mask[np.setdiff1d(np.arange(self.num_nodes), e_parent)] = True

        e_parent = np.asarray(e_parent); e_child = np.asarray(e_child)
        e_owner = np.asarray(e_owner); e_slot = np.asarray(e_slot)
        e_chance = np.asarray(e_chance); e_depth = np.asarray(e_depth)

        # group edges by depth of their parent, for top-down / bottom-up sweeps
        self.levels = []
        for d in range(e_depth.max() + 1):
            m = e_depth == d
            self.levels.append(dict(parent=e_parent[m], child=e_child[m],
                                    owner=e_owner[m], slot=e_slot[m],
                                    chance=e_chance[m]))

        # decision edges, used to aggregate Q-values per slot
        dm = e_owner != CHANCE
        self.d_parent = e_parent[dm]; self.d_child = e_child[dm]
        self.d_owner = e_owner[dm]; self.d_slot = e_slot[dm]

        # slot -> infoset id, slot -> player
        self.slot_infoset = np.zeros(self.num_slots, int)
        for i, off in enumerate(self.infoset_offset):
            self.slot_infoset[off:off + len(self.infoset_actions[i])] = i
        self.infoset_offset_arr = np.asarray(self.infoset_offset)
        self.infoset_player_arr = np.asarray(self.infoset_player)
        self.slot_player = self.infoset_player_arr[self.slot_infoset]
        self.slot_sign = np.where(self.slot_player == 0, 1.0, -1.0)
        self.max_abs_util = float(np.abs(self.node_util).max())

    def _get_infoset(self, key, player, actions):
        if key not in self._infoset_index:
            self._infoset_index[key] = len(self.infoset_keys)
            self.infoset_keys.append(key)
            self.infoset_player.append(player)
            self.infoset_actions.append(list(actions))
            self.infoset_offset.append(self.num_slots)
            self.num_slots += len(actions)
        return self._infoset_index[key]

    # ------------------------------------------------------------------
    # Policies
    # ------------------------------------------------------------------
    def uniform_policy(self):
        sizes = np.array([len(a) for a in self.infoset_actions])
        return 1.0 / sizes[self.slot_infoset]

    def segment_log_softmax(self, logits):
        """log of segment_softmax, computed without ever taking log(0)."""
        mx = np.maximum.reduceat(logits, self.infoset_offset_arr)
        shifted = logits - mx[self.slot_infoset]
        lse = np.log(np.add.reduceat(np.exp(shifted), self.infoset_offset_arr))
        return shifted - lse[self.slot_infoset]

    def segment_softmax(self, logits):
        """Softmax of ``logits`` independently within each infoset's slots."""
        mx = np.maximum.reduceat(logits, self.infoset_offset_arr)
        z = np.exp(logits - mx[self.slot_infoset])
        return z / np.add.reduceat(z, self.infoset_offset_arr)[self.slot_infoset]

    # ------------------------------------------------------------------
    # Full-feedback evaluation of a joint behavioural policy
    # ------------------------------------------------------------------
    def evaluate(self, policy):
        """Return (reach, value) for joint policy ``policy`` (flat over slots).

        reach[k, n] : reach-probability contribution of k in {player 0,
                      player 1, chance} to node n.
        value[n]    : expected return of player 0 from node n onwards.
        """
        reach = np.ones((3, self.num_nodes))
        for lv in self.levels:                                   # top-down
            prob = np.where(lv["owner"] == CHANCE, lv["chance"], policy[lv["slot"]])
            r = reach[:, lv["parent"]]
            r[lv["owner"], np.arange(len(prob))] *= prob
            reach[:, lv["child"]] = r
        value = np.where(self.terminal_mask, self.node_util, 0.0)
        for lv in reversed(self.levels):                         # bottom-up
            prob = np.where(lv["owner"] == CHANCE, lv["chance"], policy[lv["slot"]])
            value += np.bincount(lv["parent"], prob * value[lv["child"]],
                                 minlength=self.num_nodes)
        return reach, value

    def q_values(self, policy, reach=None, value=None, return_weights=False):
        """q^pi(h_i, a) for every slot, from the acting player's perspective.

        q(h_i, a) = E[return_i | reach h_i, play a] : the histories inside h_i
        are weighted by the probability that the *opponent and chance* reach
        them (the player's own reach is identical across h_i under perfect
        recall, so it cancels in the conditional expectation).
        """
        if reach is None:
            reach, value = self.evaluate(policy)
        opp = 1 - self.d_owner
        w = reach[opp, self.d_parent] * reach[CHANCE, self.d_parent]
        num = np.bincount(self.d_slot, w * value[self.d_child], minlength=self.num_slots)
        den = np.bincount(self.d_slot, w, minlength=self.num_slots)
        q = np.divide(num, den, out=np.zeros_like(num), where=den > 0) * self.slot_sign
        if return_weights:   # den = opponent-and-chance reach of the infoset
            return q, den
        return q

    def own_reach(self, policy, reach=None):
        """Probability that each slot's player plays to reach its infoset."""
        if reach is None:
            reach, _ = self.evaluate(policy)
        r = np.zeros(self.num_slots)
        r[self.d_slot] = reach[self.d_owner, self.d_parent]
        return r

    # ------------------------------------------------------------------
    # Interop with OpenSpiel
    # ------------------------------------------------------------------
    def to_openspiel_dict(self, policy):
        out = {}
        for i, key in enumerate(self.infoset_keys):
            off = self.infoset_offset[i]
            acts = self.infoset_actions[i]
            out[key] = [(a, float(policy[off + k])) for k, a in enumerate(acts)]
        return out

    def exploitability(self, policy):
        """Exact exploitability (NashConv / 2) via OpenSpiel's C++ best response."""
        return pyspiel.exploitability(self.game, self.to_openspiel_dict(policy))

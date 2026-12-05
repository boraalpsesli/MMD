"""Behavioural-form Magnetic Mirror Descent (Sokota et al., ICLR 2023).

At every information state h_i of both players, simultaneously:

    pi_{t+1}(h_i)  ∝  [ pi_t(h_i) * rho(h_i)^(alpha*eta) * exp(eta * q_t(h_i)) ]^(1 / (1 + alpha*eta))

(paper eq. 12 applied per information state, Sections E, G.4, H.3, H.5).
Done in log space:

    logit = ( log pi_t + alpha*eta * log rho + eta * q_t ) / (1 + alpha*eta)
    pi_{t+1} = softmax(logit) within each information state.

With a uniform magnet, rho is constant inside an information state and drops
out after normalisation, which is why the paper writes the update without it.

Variants
--------
* fixed:          constant eta, alpha, uniform magnet          (Fig. 2 top)
* annealing:      eta_t = c_eta/sqrt(t), alpha_t = c_alpha/sqrt(t)  (Fig. 2 bottom, H.3)
* moving magnet:  rho_{t+1} ∝ rho_t^(1-eta_tilde) pi_{t+1}^eta_tilde  (Fig. 2 bottom, H.5)
* weighted:       eta at h_i multiplied by the player's own reach prob (H.3)
"""

import numpy as np

from .tree import FlatGame


def constant(value):
    return lambda t: value


def inv_sqrt(coef):
    """coef / sqrt(t), t = 1, 2, ..."""
    return lambda t: coef / np.sqrt(t)


class MMD:
    def __init__(self, game, eta, alpha, magnet="uniform", magnet_lr=None,
                 weighted=False, q_fn=None):
        """
        game      : FlatGame or OpenSpiel game / game string
        eta,alpha : floats or callables t -> value (t starts at 1)
        magnet    : "uniform" or a flat policy vector
        magnet_lr : eta_tilde for a moving magnet (None = fixed magnet)
        weighted  : scale eta (and alpha*eta) by own reach probability
        q_fn      : optional replacement Q-function (used by extensions)
        """
        self.g = game if isinstance(game, FlatGame) else FlatGame(game)
        self.eta = eta if callable(eta) else constant(eta)
        self.alpha = alpha if callable(alpha) else constant(alpha)
        self.policy = self.g.uniform_policy()
        self.magnet = (self.g.uniform_policy() if isinstance(magnet, str)
                       else np.asarray(magnet, float).copy())
        self.magnet_lr = magnet_lr
        self.weighted = weighted
        self.q_fn = q_fn or self.g.q_values
        self.t = 0

    def step(self):
        self.t += 1
        eta, alpha = self.eta(self.t), self.alpha(self.t)
        reach, value = self.g.evaluate(self.policy)
        q = self.q_fn(self.policy, reach, value)

        if self.weighted:
            eta = eta * self.g.own_reach(self.policy, reach)   # per-slot stepsize

        logits = (np.log(self.policy) + alpha * eta * np.log(self.magnet) + eta * q) \
            / (1.0 + alpha * eta)
        self.policy = self.g.segment_softmax(logits)

        if self.magnet_lr is not None:
            lr = self.magnet_lr
            self.magnet = self.g.segment_softmax(
                (1 - lr) * np.log(self.magnet) + lr * np.log(self.policy))
        return self.policy

    def exploitability(self):
        return self.g.exploitability(self.policy)

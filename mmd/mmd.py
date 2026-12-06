"""Behavioural-form Magnetic Mirror Descent (Sokota et al., ICLR 2023).

At every information state h_i of both players, simultaneously:

    pi_{t+1}(h_i)  ∝  [ pi_t(h_i) * rho(h_i)^(alpha*eta) * exp(eta * q_t(h_i)) ]^(1 / (1 + alpha*eta))

(paper eq. 12 applied per information state, Sections E, G.4, H.3, H.5).
Done in log space. The policy and magnet are *stored* as log-probabilities:
storing probabilities and taking np.log each step underflows to log(0) = -inf
in Leduc (an action whose probability reaches 0.0 can then never recover).

    logit = ( log pi_t + alpha*eta * log rho + eta * q_t ) / (1 + alpha*eta)
    pi_{t+1} = softmax(logit) within each information state.

With a uniform magnet, rho is constant inside an information state and drops
out after normalisation, which is why the paper writes the update without it.

Variants
--------
* fixed:          constant eta, alpha, uniform magnet          (Fig. 2 top)
* annealing:      eta_t = c_eta/sqrt(t), alpha_t = c_alpha/sqrt(t)  (Fig. 2 bottom, H.3)
* moving magnet:  rho_{t+1} ∝ rho_t^(1-eta_tilde) pi_{t+1}^eta_tilde  (Fig. 2 bottom, H.5)
* weighted:       eta at h_i multiplied by P(h_i), the probability of reaching h_i
                  under the current joint policy, chance included (H.3). The paper
                  says only "the probability of reaching that information state";
                  we take the full reach because the paper motivates the variant by
                  on-policy sampling, where h_i is visited with exactly that probability.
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
        weighted  : scale eta (and alpha*eta) by the reach probability of h_i
        q_fn      : optional replacement Q-function (used by extensions)
        """
        self.g = game if isinstance(game, FlatGame) else FlatGame(game)
        self.eta = eta if callable(eta) else constant(eta)
        self.alpha = alpha if callable(alpha) else constant(alpha)
        self.log_policy = np.log(self.g.uniform_policy())
        self.log_magnet = np.log(self.g.uniform_policy() if isinstance(magnet, str)
                                 else np.asarray(magnet, float))
        self.magnet_lr = magnet_lr
        self.weighted = weighted
        self.q_fn = q_fn or self.g.q_values
        self.t = 0

    def step(self):
        self.t += 1
        eta, alpha = self.eta(self.t), self.alpha(self.t)
        reach, value = self.g.evaluate(self.policy)
        q = self.q_fn(self.policy, reach, value)

        if self.weighted:   # per-slot stepsize: own reach x (opponent and chance) reach
            _, others = self.g.q_values(self.policy, reach, value, return_weights=True)
            eta = eta * self.g.own_reach(self.policy, reach) * others

        logits = (self.log_policy + alpha * eta * self.log_magnet + eta * q) \
            / (1.0 + alpha * eta)
        self.log_policy = self.g.segment_log_softmax(logits)

        if self.magnet_lr is not None:
            lr = self.magnet_lr
            self.log_magnet = self.g.segment_log_softmax(
                (1 - lr) * self.log_magnet + lr * self.log_policy)
        return self.policy

    @property
    def policy(self):
        return np.exp(self.log_policy)

    @property
    def magnet(self):
        return np.exp(self.log_magnet)

    def exploitability(self):
        return self.g.exploitability(self.policy)

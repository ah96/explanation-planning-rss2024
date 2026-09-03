"""Bayesian belief over the explainee's user type.

The robot starts from the population prior over types and updates after each
interaction. Observation model: after presenting configuration x, the user
returns a noisy satisfaction rating
    y = U_k(x) + eps,   eps ~ N(0, noise_std^2)
where k is the user's true (hidden) type. The likelihood of each candidate
type is a Gaussian centred on that type's predicted satisfaction, which is
the continuous analogue of the Bernoulli preference variables in the paper.
"""

import numpy as np

from .preferences import Population


class TypeBelief:
    def __init__(self, population: Population, noise_std: float = 0.15):
        self.population = population
        self.noise_std = float(noise_std)
        self.probs = population.weights  # start at the population prior

    def update(self, x: np.ndarray, rating: float) -> None:
        preds = np.array([t.utility(x) for t in self.population.types])
        loglik = -0.5 * ((rating - preds) / self.noise_std) ** 2
        posterior = self.probs * np.exp(loglik - loglik.max())
        total = posterior.sum()
        if total <= 0 or not np.isfinite(total):
            return  # uninformative observation; keep the current belief
        self.probs = posterior / total

    def update_binary(self, x: np.ndarray, accepted: bool) -> None:
        """Binary feedback: the user accepts the explanation with probability
        equal to their satisfaction U_k(x) — the continuous analogue of the
        Bernoulli preference variables in the discrete model."""
        preds = np.clip(
            np.array([t.utility(x) for t in self.population.types]), 1e-6, 1 - 1e-6
        )
        lik = preds if accepted else 1.0 - preds
        posterior = self.probs * lik
        total = posterior.sum()
        if total <= 0 or not np.isfinite(total):
            return
        self.probs = posterior / total

    def expected_utility(self, x: np.ndarray) -> float:
        return self.population.mixture_utility(x, weights=self.probs)

    def entropy(self) -> float:
        p = self.probs[self.probs > 0]
        return float(-(p * np.log(p)).sum())

    def map_type(self) -> int:
        return int(np.argmax(self.probs))

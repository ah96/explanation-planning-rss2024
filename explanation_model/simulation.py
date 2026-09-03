"""Personalized vs. generic explanation policies over repeated interactions.

Answers the sample-complexity question empirically: after how many
interactions N* does the personalized policy (Bayesian belief over user
types, explanation chosen to maximize belief-expected satisfaction)
outperform the single generic style (the argmax of the population surface)?
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.optimize

from .belief import TypeBelief
from .preferences import Population


@dataclass
class ExperimentConfig:
    n_interactions: int = 15
    n_episodes: int = 500
    noise_std: float = 0.15
    # "rating": noisy satisfaction score in [0,1]+noise (informative, fast).
    # "binary": accept/reject drawn as Bernoulli(U_k(x)) — the continuous
    # analogue of the paper's Bernoulli preference variables (slower).
    feedback: str = "rating"
    seed: int = 0


@dataclass
class ExperimentResult:
    generic_x: np.ndarray
    # arrays of shape (n_episodes, n_interactions)
    personalized_utility: np.ndarray
    generic_utility: np.ndarray
    # per-step mean distance of the personalized choice from the generic style
    mode_distance: np.ndarray
    posterior_entropy: np.ndarray
    crossing_n: int | None = None  # first n with mean personalized > mean generic
    sustained_n: int | None = None  # first n after which it stays ahead
    n90: int | None = None  # first n reaching 90% of the final personalization gain

    @property
    def mean_personalized(self) -> np.ndarray:
        return self.personalized_utility.mean(axis=0)

    @property
    def mean_generic(self) -> np.ndarray:
        return self.generic_utility.mean(axis=0)


def _argmax_mixture(population: Population, weights: np.ndarray,
                    starts: list[np.ndarray], bounds) -> np.ndarray:
    """Numerically maximize the belief-weighted mixture utility (multistart)."""
    best_x, best_v = None, -np.inf
    for x0 in starts:
        res = scipy.optimize.minimize(
            lambda x: -population.mixture_utility(x, weights=weights),
            x0=x0, bounds=bounds, method="L-BFGS-B",
        )
        v = -res.fun
        if v > best_v:
            best_x, best_v = res.x, v
    return best_x


def run_experiment(
    population: Population,
    generic_x: np.ndarray,
    config: ExperimentConfig | None = None,
) -> ExperimentResult:
    """Monte Carlo over explainees drawn from the population.

    Each episode: sample a true user type; the robot keeps a TypeBelief,
    presents the configuration maximizing belief-expected satisfaction,
    receives a noisy rating from the true type, and updates. Utility is
    recorded noise-free (the true type's satisfaction with what was shown);
    the generic policy always presents `generic_x`.

    Explainee types are drawn from a random stream separate from the
    feedback noise, so runs with the same seed and episode count see the
    same explainees regardless of feedback mode or interaction count; the
    generic baseline is therefore identical across such runs.
    """
    if config is None:
        config = ExperimentConfig()
    rng_types, rng_obs = (np.random.default_rng(s)
                          for s in np.random.SeedSequence(config.seed).spawn(2))
    dim = population.dim
    bounds = tuple((0.0, 1.0) for _ in range(dim))
    starts = [t.mu.copy() for t in population.types] + [np.asarray(generic_x, float)]

    n_ep, n_it = config.n_episodes, config.n_interactions
    pers = np.zeros((n_ep, n_it))
    gen = np.zeros((n_ep, n_it))
    dist = np.zeros((n_ep, n_it))
    ent = np.zeros((n_ep, n_it))

    for ep in range(n_ep):
        k = population.sample_type(rng_types)
        true_type = population.types[k]
        belief = TypeBelief(population, noise_std=config.noise_std)
        for n in range(n_it):
            x = _argmax_mixture(population, belief.probs, starts, bounds)
            pers[ep, n] = true_type.utility(x)
            gen[ep, n] = true_type.utility(generic_x)
            dist[ep, n] = np.linalg.norm(x - generic_x)
            ent[ep, n] = belief.entropy()
            u = true_type.utility(x)
            if config.feedback == "binary":
                belief.update_binary(x, accepted=rng_obs.random() < u)
            else:
                belief.update(x, u + rng_obs.normal(0.0, config.noise_std))

    result = ExperimentResult(
        generic_x=np.asarray(generic_x, float),
        personalized_utility=pers,
        generic_utility=gen,
        mode_distance=dist.mean(axis=0),
        posterior_entropy=ent.mean(axis=0),
    )

    mean_p, mean_g = result.mean_personalized, result.mean_generic
    ahead = mean_p > mean_g + 1e-12
    if ahead.any():
        result.crossing_n = int(np.argmax(ahead)) + 1  # 1-based interaction count
        # first index after which the personalized policy never falls behind
        for n in range(n_it):
            if ahead[n:].all():
                result.sustained_n = n + 1
                break
    final_gain = mean_p[-1] - mean_g[-1]
    if final_gain > 0:
        reached = mean_p - mean_g >= 0.9 * final_gain
        if reached.any():
            result.n90 = int(np.argmax(reached)) + 1
    return result

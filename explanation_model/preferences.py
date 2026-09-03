"""User explanation-preference models over a continuous attribute space.

The discrete model of the paper encodes preferences as Bernoulli variables
over binary attribute values (rich/poor detail, long/short duration, ...).
Here the attributes are relaxed to a continuous configuration space
x in [0, 1]^dim, by convention:

    x[0] = detail level   (0 = poor/concise ... 1 = rich)
    x[1] = duration       (0 = short        ... 1 = long)
    x[2] = scope          (0 = local        ... 1 = global)   [optional 3rd dim]

A user type k is an *ideal point* mu_k with a smooth Gaussian satisfaction
response; the population is a finite mixture of types.
"""

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

ATTRIBUTE_NAMES = ("detail", "duration", "scope")


def attribute_symbols(dim: int) -> tuple[sp.Symbol, ...]:
    """Sympy symbols for the first `dim` explanation attributes."""
    if not 2 <= dim <= 3:
        raise ValueError("attribute space must be 2D or 3D")
    return sp.symbols(ATTRIBUTE_NAMES[:dim], real=True)


@dataclass
class UserType:
    """An explainee type: ideal explanation mu with response covariance Sigma.

    Satisfaction with configuration x is
        U_k(x) = peak * exp(-1/2 (x - mu)^T Sigma^-1 (x - mu))
    """

    name: str
    mu: np.ndarray
    sigma: np.ndarray  # covariance matrix (dim x dim) or 1D array of variances
    weight: float = 1.0  # unnormalized share of the population
    peak: float = 1.0  # satisfaction at the ideal point

    def __post_init__(self):
        self.mu = np.atleast_1d(np.asarray(self.mu, dtype=float))
        sigma = np.asarray(self.sigma, dtype=float)
        if sigma.ndim == 1:
            sigma = np.diag(sigma)
        self.sigma = sigma
        if self.sigma.shape != (self.dim, self.dim):
            raise ValueError(f"sigma shape {self.sigma.shape} does not match mu dim {self.dim}")
        self._sigma_inv = np.linalg.inv(self.sigma)

    @property
    def dim(self) -> int:
        return self.mu.shape[0]

    def utility(self, x: np.ndarray) -> float:
        d = np.asarray(x, dtype=float) - self.mu
        return float(self.peak * np.exp(-0.5 * d @ self._sigma_inv @ d))

    def symbolic_utility(self, variables: tuple[sp.Symbol, ...]) -> sp.Expr:
        d = sp.Matrix([v - m for v, m in zip(variables, self.mu)])
        quad = (d.T * sp.Matrix(self._sigma_inv) * d)[0, 0]
        return self.peak * sp.exp(-sp.Rational(1, 2) * quad)


@dataclass
class Population:
    """A finite mixture of user types with normalized weights."""

    types: list[UserType]
    _weights: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        if not self.types:
            raise ValueError("population needs at least one user type")
        dims = {t.dim for t in self.types}
        if len(dims) != 1:
            raise ValueError("all user types must share the attribute dimension")
        w = np.array([t.weight for t in self.types], dtype=float)
        if np.any(w < 0) or w.sum() <= 0:
            raise ValueError("weights must be non-negative and not all zero")
        self._weights = w / w.sum()

    @property
    def dim(self) -> int:
        return self.types[0].dim

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()

    def mixture_utility(self, x: np.ndarray, weights: np.ndarray | None = None) -> float:
        """Expected satisfaction of configuration x under type weights
        (population prior by default, or any belief over types)."""
        w = self._weights if weights is None else np.asarray(weights, dtype=float)
        return float(sum(wk * t.utility(x) for wk, t in zip(w, self.types)))

    def symbolic_mixture(
        self,
        variables: tuple[sp.Symbol, ...],
        weights: np.ndarray | None = None,
    ) -> sp.Expr:
        w = self._weights if weights is None else np.asarray(weights, dtype=float)
        return sp.Add(*(sp.Float(wk) * t.symbolic_utility(variables)
                        for wk, t in zip(w, self.types)))

    def sample_type(self, rng: np.random.Generator) -> int:
        return int(rng.choice(len(self.types), p=self._weights))

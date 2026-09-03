"""Continuous extension of the probabilistic explanation-planning model.

Implements the pipeline described as future work for
"Towards Probabilistic Planning of Explanations for Robot Navigation"
(Halilovic, Krivic, Canal; arXiv:2411.05022, RSS 2024 workshop):

1. Explanation attributes relaxed from binary to continuous (detail level,
   duration, optionally scope) -> smooth utility surfaces.
2. User types as ideal points with Gaussian satisfaction responses;
   the population is a mixture of types.
3. A hybrid symbolic-numeric critical-point solver (sympy + scipy) that
   finds and classifies maxima / minima / saddles of the utility surfaces,
   verified against the closed-form second-derivative test in 2D.
4. Bayesian belief updating over user types from interaction feedback,
   yielding the interaction count N* at which personalized explanations
   pull ahead of the single generic style.
"""

from .preferences import UserType, Population
from .critical_points import CriticalPoint, CriticalPointSolver
from .belief import TypeBelief
from .simulation import ExperimentConfig, run_experiment

__all__ = [
    "UserType",
    "Population",
    "CriticalPoint",
    "CriticalPointSolver",
    "TypeBelief",
    "ExperimentConfig",
    "run_experiment",
]

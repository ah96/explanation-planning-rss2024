"""Sanity tests. Run with:  python tests/test_model.py  (plain asserts, no pytest needed)."""

import pathlib
import sys

import numpy as np
import sympy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from explanation_model import CriticalPointSolver, Population, TypeBelief, UserType
from explanation_model.preferences import attribute_symbols


def test_solver_against_closed_forms():
    """The solver must reproduce textbook second-derivative-test cases."""
    x, y = sp.symbols("x y", real=True)

    # single interior maximum at (0.5, 0.5)
    expr = -((x - 0.5) ** 2 + (y - 0.5) ** 2)
    pts = CriticalPointSolver(expr, (x, y)).find()
    assert len(pts) == 1 and pts[0].kind == "maximum", pts
    assert np.allclose(pts[0].x, [0.5, 0.5], atol=1e-6)

    # classic saddle x^2 - y^2, shifted into the unit box
    expr = (x - 0.5) ** 2 - (y - 0.5) ** 2
    pts = CriticalPointSolver(expr, (x, y)).find()
    assert len(pts) == 1 and pts[0].kind == "saddle", pts
    assert pts[0].discriminant < 0

    # interior minimum
    expr = (x - 0.3) ** 2 + (y - 0.7) ** 2
    pts = CriticalPointSolver(expr, (x, y)).find()
    assert len(pts) == 1 and pts[0].kind == "minimum", pts

    # 3D: maximum of a Gaussian bump (eigenvalue classification, no 2D test)
    z = sp.symbols("z", real=True)
    expr = sp.exp(-((x - 0.4) ** 2 + (y - 0.6) ** 2 + (z - 0.5) ** 2))
    pts = CriticalPointSolver(expr, (x, y, z), seeds_per_axis=4).find()
    assert any(p.kind == "maximum" and np.allclose(p.x, [0.4, 0.6, 0.5], atol=1e-5)
               for p in pts), pts
    print("solver closed-form tests passed")


def test_bimodal_mixture_has_saddle():
    """Two well-separated user types -> two maxima and a saddle between them."""
    pop = Population(types=[
        UserType("a", mu=[0.2, 0.2], sigma=[0.03, 0.03], weight=0.5),
        UserType("b", mu=[0.8, 0.8], sigma=[0.03, 0.03], weight=0.5),
    ])
    variables = attribute_symbols(2)
    solver = CriticalPointSolver(pop.symbolic_mixture(variables), variables)
    kinds = sorted(p.kind for p in solver.find())
    assert kinds.count("maximum") == 2, kinds
    assert kinds.count("saddle") == 1, kinds
    print("bimodal saddle test passed")


def test_belief_converges_to_true_type():
    pop = Population(types=[
        UserType("a", mu=[0.2, 0.2], sigma=[0.03, 0.03], weight=0.5),
        UserType("b", mu=[0.8, 0.8], sigma=[0.03, 0.03], weight=0.5),
    ])
    rng = np.random.default_rng(1)
    true = pop.types[1]
    belief = TypeBelief(pop, noise_std=0.1)
    for _ in range(10):
        x = rng.uniform(0, 1, size=2)
        belief.update(x, true.utility(x) + rng.normal(0, 0.1))
    assert belief.map_type() == 1
    assert belief.probs[1] > 0.95, belief.probs
    print("belief convergence test passed")


def test_utility_bounds():
    t = UserType("u", mu=[0.5, 0.5], sigma=[0.05, 0.05])
    assert abs(t.utility(t.mu) - 1.0) < 1e-12
    assert 0 < t.utility([0.0, 0.0]) < 1.0
    print("utility bounds test passed")


if __name__ == "__main__":
    test_utility_bounds()
    test_solver_against_closed_forms()
    test_bimodal_mixture_has_saddle()
    test_belief_converges_to_true_type()
    print("all tests passed")

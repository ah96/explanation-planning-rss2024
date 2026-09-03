"""Hybrid symbolic-numeric critical-point solver for 2D/3D utility surfaces.

This is the slot the collaborating student's solver would occupy:
- the gradient and Hessian are derived *symbolically* (sympy),
- stationary points are located *numerically* (multistart Newton on the
  lambdified gradient, scipy),
- classification uses the Hessian eigenvalues and, in 2D, is cross-checked
  against the closed-form second-derivative test
      D = f_xx * f_yy - f_xy^2
  (D > 0, f_xx < 0 -> maximum; D > 0, f_xx > 0 -> minimum; D < 0 -> saddle).
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import scipy.optimize
import sympy as sp

MAXIMUM = "maximum"
MINIMUM = "minimum"
SADDLE = "saddle"
DEGENERATE = "degenerate"


@dataclass
class CriticalPoint:
    x: np.ndarray
    value: float
    kind: str
    hessian_eigenvalues: np.ndarray
    # 2D only: discriminant of the closed-form second-derivative test, else None
    discriminant: float | None = None

    def __str__(self):
        coords = ", ".join(f"{v:.4f}" for v in self.x)
        eigs = ", ".join(f"{v:.3g}" for v in self.hessian_eigenvalues)
        s = f"{self.kind:>10} at ({coords})  U={self.value:.4f}  eig(H)=[{eigs}]"
        if self.discriminant is not None:
            s += f"  D={self.discriminant:.3g}"
        return s


class CriticalPointSolver:
    """Finds and classifies the critical points of a smooth expression
    over a box (default: the unit attribute box [0,1]^dim)."""

    def __init__(
        self,
        expr: sp.Expr,
        variables: tuple[sp.Symbol, ...],
        bounds: tuple[tuple[float, float], ...] | None = None,
        seeds_per_axis: int = 7,
        tol: float = 1e-9,
        merge_tol: float = 1e-4,
        degenerate_tol: float = 1e-7,
    ):
        self.expr = expr
        self.variables = tuple(variables)
        self.dim = len(self.variables)
        if not 2 <= self.dim <= 3:
            raise ValueError("solver handles 2D and 3D surfaces")
        self.bounds = bounds or tuple((0.0, 1.0) for _ in range(self.dim))
        self.seeds_per_axis = seeds_per_axis
        self.tol = tol
        self.merge_tol = merge_tol
        self.degenerate_tol = degenerate_tol

        grad = [sp.diff(expr, v) for v in self.variables]
        hess = sp.hessian(expr, self.variables)
        self._f = sp.lambdify(self.variables, expr, "numpy")
        self._grad = sp.lambdify(self.variables, grad, "numpy")
        self._hess = sp.lambdify(self.variables, hess, "numpy")

    def value(self, x: np.ndarray) -> float:
        return float(self._f(*np.asarray(x, dtype=float)))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._grad(*np.asarray(x, dtype=float)), dtype=float)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self._hess(*np.asarray(x, dtype=float)), dtype=float)

    # -- location ----------------------------------------------------------

    def _seeds(self):
        axes = [np.linspace(lo, hi, self.seeds_per_axis) for lo, hi in self.bounds]
        return product(*axes)

    def _inside(self, x: np.ndarray, slack: float = 1e-6) -> bool:
        return all(lo - slack <= xi <= hi + slack
                   for xi, (lo, hi) in zip(x, self.bounds))

    def find(self) -> list[CriticalPoint]:
        """Multistart root-finding on grad f = 0, deduplicated and classified,
        sorted by descending surface value."""
        found: list[np.ndarray] = []
        for seed in self._seeds():
            sol = scipy.optimize.root(
                lambda x: self.gradient(x), np.array(seed, dtype=float), tol=self.tol
            )
            if not sol.success:
                continue
            x = sol.x
            if not self._inside(x):
                continue
            if np.linalg.norm(self.gradient(x)) > 1e-6:
                continue
            if any(np.linalg.norm(x - y) < self.merge_tol for y in found):
                continue
            found.append(x)
        points = [self._classify(x) for x in found]
        points.sort(key=lambda p: -p.value)
        return points

    # -- classification ----------------------------------------------------

    def _classify(self, x: np.ndarray) -> CriticalPoint:
        h = self.hessian(x)
        eigs = np.linalg.eigvalsh(h)
        scale = max(1.0, float(np.max(np.abs(eigs))))
        if np.any(np.abs(eigs) < self.degenerate_tol * scale):
            kind = DEGENERATE
        elif np.all(eigs < 0):
            kind = MAXIMUM
        elif np.all(eigs > 0):
            kind = MINIMUM
        else:
            kind = SADDLE

        discriminant = None
        if self.dim == 2:
            discriminant = float(h[0, 0] * h[1, 1] - h[0, 1] ** 2)
            self._check_second_derivative_test(kind, h, discriminant)

        return CriticalPoint(
            x=x, value=self.value(x), kind=kind,
            hessian_eigenvalues=eigs, discriminant=discriminant,
        )

    def _check_second_derivative_test(self, kind: str, h: np.ndarray, d: float):
        """Cross-check the eigenvalue classification against the closed-form
        2D second-derivative test; a disagreement means a solver bug."""
        if kind == DEGENERATE:
            return
        if d < 0:
            closed_form = SADDLE
        elif h[0, 0] < 0:
            closed_form = MAXIMUM
        else:
            closed_form = MINIMUM
        if closed_form != kind:
            raise AssertionError(
                f"second-derivative test ({closed_form}) disagrees with "
                f"eigenvalue classification ({kind}); D={d}, H={h}"
            )

    # -- convenience -------------------------------------------------------

    def global_maximum(self) -> CriticalPoint:
        """Best interior maximum; falls back to a grid+polish search when the
        surface has no interior maximum inside the box (optimum on boundary)."""
        interior = [p for p in self.find() if p.kind == MAXIMUM]
        if interior:
            return max(interior, key=lambda p: p.value)
        best = scipy.optimize.minimize(
            lambda x: -self.value(x),
            x0=self._best_grid_point(),
            bounds=self.bounds,
            method="L-BFGS-B",
        )
        x = best.x
        return CriticalPoint(
            x=x, value=self.value(x), kind="boundary-maximum",
            hessian_eigenvalues=np.linalg.eigvalsh(self.hessian(x)),
        )

    def _best_grid_point(self) -> np.ndarray:
        best_x, best_v = None, -np.inf
        for seed in self._seeds():
            v = self.value(np.array(seed))
            if v > best_v:
                best_x, best_v = np.array(seed, dtype=float), v
        return best_x

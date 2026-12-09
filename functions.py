"""Test problems. A Problem bundles a function, its derivatives and the facts
the figures and the tests need about it (minimizer, Lipschitz constant, box)."""

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np


@dataclass
class Problem:
    name: str
    # f(p) with p = (x, y): two scalars, or two arrays of the same shape (a grid).
    f: Callable
    grad: Callable  # grad(p) -> array of shape (2,)
    hess: Callable  # hess(p) -> array of shape (2, 2)
    # Lipschitz constant of grad. If grad is not globally Lipschitz, a bound
    # valid on the plotting box.
    L: float
    x_star: np.ndarray  # unconstrained minimizer
    f_star: float  # f(x_star)
    xlim: Tuple[float, float]  # plotting box
    ylim: Tuple[float, float]
    # Optional constraint: project(p) is the orthogonal projection onto the
    # feasible set, and project.value(p) >= 0 exactly on that set (used to draw it).
    project: Optional[Callable] = None
    x_star_constrained: Optional[np.ndarray] = None  # minimizer on the feasible set

    @property
    def f_star_constrained(self):
        return self.f(self.x_star_constrained)


@dataclass
class HalfPlane:
    """The set {p : a·p >= b}. Calling it projects a point onto the set."""

    a: np.ndarray
    b: float

    def value(self, p):
        # a·p - b, >= 0 on the set. Like f, accepts a grid p = (X, Y).
        x, y = p
        return self.a[0] * x + self.a[1] * y - self.b

    def __call__(self, p):
        # Orthogonal projection. If p violates the constraint, move it back
        # onto the line a·p = b along the normal a.
        gap = self.b - self.a @ p
        if gap <= 0:
            return p
        return p + gap / (self.a @ self.a) * self.a


def lipschitz_mm_step(problem):
    """Returns x_k -> argmin of the Lipschitz majorizer of problem.f at x_k (for methods.mm)."""

    def argmin_majorant(x_k):
        # g(x | x_k) = f(x_k) + grad(x_k)·(x - x_k) + L/2 * ||x - x_k||^2.
        # Its minimizer is found by setting its gradient to zero.
        return x_k - problem.grad(x_k) / problem.L

    return argmin_majorant


def lipschitz_majorant(problem):
    """Returns majorant(x, x_k) = g(x | x_k), the quadratic Lipschitz majorizer
    of problem.f at x_k. x is p = (x, y) as for f: two scalars, or two arrays of
    the same shape (a grid); x_k is an array of shape (2,)."""

    def majorant(x, x_k):
        # STUB: return f(x_k) + grad(x_k)·(x - x_k) + L/2 * ||x - x_k||^2,
        # written so that it also works when x is a grid (X, Y).
        raise NotImplementedError("lipschitz_majorant is a stub")

    return majorant


# --- Quadratic: f(x, y) = x² + 10y² -----------------------------------------


def quadratic_f(p):
    x, y = p
    return x**2 + 10 * y**2


def quadratic_grad(p):
    x, y = p
    return np.array([2 * x, 20 * y])


def quadratic_hess(p):
    return np.array([[2.0, 0.0], [0.0, 20.0]])


QUADRATIC = Problem(
    name="quadratic",
    f=quadratic_f,
    grad=quadratic_grad,
    hess=quadratic_hess,
    L=20.0,  # largest eigenvalue of the (constant) Hessian
    x_star=np.array([0.0, 0.0]),
    f_star=0.0,
    xlim=(-3.0, 3.0),
    ylim=(-3.0, 3.0),
    # Constraint x + y >= 1. Its minimizer comes from the Lagrange conditions:
    # (2x, 20y) = λ(1, 1) and x + y = 1 give (10/11, 1/11).
    project=HalfPlane(a=np.array([1.0, 1.0]), b=1.0),
    x_star_constrained=np.array([10 / 11, 1 / 11]),
)


# --- Rosenbrock: f(x, y) = (a - x)² + b (y - x²)², a = 1, b = 100 ------------


def rosenbrock_f(p, a=1.0, b=100.0):
    # STUB: return (a - x)**2 + b * (y - x**2)**2. Must work on grids like quadratic_f.
    raise NotImplementedError("rosenbrock_f is a stub")


def rosenbrock_grad(p, a=1.0, b=100.0):
    # STUB: return np.array([df/dx, df/dy]).
    raise NotImplementedError("rosenbrock_grad is a stub")


def rosenbrock_hess(p, a=1.0, b=100.0):
    # STUB: return the 2×2 Hessian as an np.array.
    raise NotImplementedError("rosenbrock_hess is a stub")


ROSENBROCK = Problem(
    name="rosenbrock",
    f=rosenbrock_f,
    grad=rosenbrock_grad,
    hess=rosenbrock_hess,
    # grad is not globally Lipschitz. 5327 bounds the largest Hessian eigenvalue
    # on the plotting box (reached at (±2, -1)); outside the box it is not valid.
    L=5327.0,
    x_star=np.array([1.0, 1.0]),  # (a, a²)
    f_star=0.0,
    xlim=(-2.0, 2.0),
    ylim=(-1.0, 3.0),
)


PROBLEMS = {problem.name: problem for problem in (QUADRATIC, ROSENBROCK)}

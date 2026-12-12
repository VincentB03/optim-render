"""Test problems. A Problem bundles a function, its derivatives and the facts
the figures and the tests need about it (minimizer, Lipschitz constant, box)."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeAlias

import numpy as np

# Where a function accepts them, the two coordinates of one point (an array of
# shape (2,) or a pair of numbers), or those of a whole grid (two arrays of the
# same shape).
Coordinates: TypeAlias = np.ndarray | tuple[np.ndarray, np.ndarray] | tuple[float, float]


class Constraint(Protocol):
    """A feasible set: value(p) >= 0 exactly on it, and calling it projects a point onto it."""

    def value(self, p: Coordinates) -> float | np.ndarray: ...

    def __call__(self, p: np.ndarray) -> np.ndarray: ...


@dataclass
class Problem:
    name: str
    # f(p) with p = (x, y): two scalars, or two arrays of the same shape (a grid).
    f: Callable[[Coordinates], float | np.ndarray]
    grad: Callable[[Coordinates], np.ndarray]  # grad(p) -> array of shape (2,)
    hess: Callable[[Coordinates], np.ndarray]  # hess(p) -> array of shape (2, 2)
    xlim: tuple[float, float]  # plotting box
    ylim: tuple[float, float]
    # Lipschitz constant of grad. If grad is not globally Lipschitz, a bound
    # valid on the plotting box; None if there is none (KL: grad blows up at 0).
    L: float | None = None
    # Unconstrained minimizer and f there; None if there is none to show
    # (KL: the problem only makes sense on h >= 0).
    x_star: np.ndarray | None = None
    f_star: float | None = None
    # Optional constraint: project(p) is the orthogonal projection onto the
    # feasible set, and project.value(p) >= 0 exactly on that set (used to draw it).
    project: Constraint | None = None
    x_star_constrained: np.ndarray | None = None  # minimizer on the feasible set
    axis_labels: tuple[str, str] = ("x", "y")  # names of the two coordinates

    @property
    def f_star_constrained(self) -> float:
        return self.f(self.x_star_constrained)


@dataclass
class HalfPlane:
    """The set {p : a·p >= b}. Calling it projects a point onto the set."""

    a: np.ndarray
    b: float

    def value(self, p: Coordinates) -> float | np.ndarray:
        # a·p - b, >= 0 on the set. Like f, accepts a grid p = (X, Y).
        x, y = p
        return self.a[0] * x + self.a[1] * y - self.b

    def __call__(self, p: np.ndarray) -> np.ndarray:
        # Orthogonal projection. If p violates the constraint, move it back
        # onto the line a·p = b along the normal a.
        gap = self.b - self.a @ p
        if gap <= 0:
            return p
        return p + gap / (self.a @ self.a) * self.a


@dataclass
class Orthant:
    """The set {p : p >= 0}. Calling it projects a point onto the set."""

    def value(self, p: Coordinates) -> float | np.ndarray:
        # min(x, y), >= 0 on the set. Like f, accepts a grid p = (X, Y).
        x, y = p
        return np.minimum(x, y)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        # Orthogonal projection: negative coordinates are set to 0.
        return np.maximum(p, 0.0)


def lipschitz_mm_step(problem: Problem) -> Callable[[np.ndarray], np.ndarray]:
    """Returns x_k -> argmin of the Lipschitz majorizer of problem.f at x_k (for methods.mm)."""

    def argmin_majorant(x_k: np.ndarray) -> np.ndarray:
        # g(x | x_k) = f(x_k) + grad(x_k)·(x - x_k) + L/2 * ||x - x_k||^2.
        # Its minimizer is found by setting its gradient to zero.
        return x_k - problem.grad(x_k) / problem.L

    return argmin_majorant


def lipschitz_majorant(
    problem: Problem,
) -> Callable[[Coordinates, np.ndarray], float | np.ndarray]:
    """Returns majorant(x, x_k) = g(x | x_k), the quadratic Lipschitz majorizer
    of problem.f at x_k. x is p = (x, y) as for f: two scalars, or two arrays of
    the same shape (a grid); x_k is an array of shape (2,)."""

    def majorant(x: Coordinates, x_k: np.ndarray) -> float | np.ndarray:
        # f(x_k) + grad(x_k)·(x - x_k) + L/2 * ||x - x_k||^2, written coordinate
        # by coordinate so that it also works when x is a grid (X, Y).
        g = problem.grad(x_k)
        dx, dy = x[0] - x_k[0], x[1] - x_k[1]
        return problem.f(x_k) + g[0] * dx + g[1] * dy + problem.L / 2 * (dx**2 + dy**2)

    return majorant


# --- Quadratic: f(x, y) = x² + 10y² -----------------------------------------


def quadratic_f(p: Coordinates) -> float | np.ndarray:
    x, y = p
    return x**2 + 10 * y**2


def quadratic_grad(p: Coordinates) -> np.ndarray:
    x, y = p
    return np.array([2 * x, 20 * y])


def quadratic_hess(p: Coordinates) -> np.ndarray:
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


def rosenbrock_f(p: Coordinates, a: float = 1.0, b: float = 100.0) -> float | np.ndarray:
    x, y = p
    return (a - x) ** 2 + b * (y - x**2) ** 2


def rosenbrock_grad(p: Coordinates, a: float = 1.0, b: float = 100.0) -> np.ndarray:
    x, y = p
    return np.array([-2 * (a - x) - 4 * b * x * (y - x**2), 2 * b * (y - x**2)])


def rosenbrock_hess(p: Coordinates, a: float = 1.0, b: float = 100.0) -> np.ndarray:
    x, y = p
    return np.array(
        [
            [2 - 4 * b * (y - x**2) + 8 * b * x**2, -4 * b * x],
            [-4 * b * x, 2 * b],
        ]
    )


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


# --- Poisson regression: f(h) = KL(v | W h) on h >= 0 -------------------------
#
# h in R²₊, v in R^m, W in R^{m×2} with positive entries, and
#   f(h) = Σ_i [ v_i log(v_i / (Wh)_i) - v_i + (Wh)_i ],   0 log 0 = 0.
# Synthetic data: m = 20, W uniform on [0.1, 1], v ~ Poisson(W h_true) with
# h_true = (2, 0), so that the constraint h_2 >= 0 is active at the minimizer.
# Seed 0 makes it active: there, ∂f/∂h_2 = 1.89 > 0.

KL_RNG = np.random.default_rng(0)
KL_W = KL_RNG.uniform(0.1, 1.0, size=(20, 2))
KL_H_TRUE = np.array([2.0, 0.0])
KL_V = KL_RNG.poisson(KL_W @ KL_H_TRUE).astype(float)


def _kl_wh(h):
    # (Wh)_i for p = h: shape (m,) for a point, (m, *grid shape) for a grid.
    h1, h2 = h
    return np.multiply.outer(KL_W[:, 0], h1) + np.multiply.outer(KL_W[:, 1], h2)


def kl_f(h: Coordinates) -> float | np.ndarray:
    wh = _kl_wh(h)
    v = KL_V.reshape((-1,) + (1,) * (wh.ndim - 1))
    # v log(v / Wh), with 0 log 0 = 0 where v = 0. np.where computes both
    # branches: the warnings of the unused one are silenced. At h = 0, Wh = 0
    # and f = +inf.
    with np.errstate(divide="ignore", invalid="ignore"):
        v_log = np.where(v > 0, v * np.log(v / wh), 0.0)
    return (v_log - v + wh).sum(axis=0)


def kl_grad(h: Coordinates) -> np.ndarray:
    # ∂f/∂h_j = Σ_i W_ij (1 - v_i / (Wh)_i), that is Wᵀ(1 - v / (Wh)).
    return KL_W.T @ (1 - KL_V / (KL_W @ h))


def kl_hess(h: Coordinates) -> np.ndarray:
    # ∂²f/∂h_j∂h_l = Σ_i W_ij W_il v_i / (Wh)_i², that is Wᵀ diag(v / (Wh)²) W.
    return KL_W.T @ ((KL_V / (KL_W @ h) ** 2)[:, None] * KL_W)


def kl_mm_step(h_k: np.ndarray) -> np.ndarray:
    """The MM update h ← h ⊙ (Wᵀ(v / (W h))) / (Wᵀ1): the exact minimizer of
    kl_majorant(·, h_k) (for methods.mm)."""
    return h_k * (KL_W.T @ (KL_V / (KL_W @ h_k))) / KL_W.sum(axis=0)


def kl_majorant(h: Coordinates, h_k: np.ndarray) -> float | np.ndarray:
    """g(h | h_k): the Jensen majorizer of f at h_k, for h_k > 0. h is p = (h_1, h_2)
    as for f: two scalars, or two arrays of the same shape (a grid).

    -log is convex and (Wh)_i = Σ_j λ_ij (W_ij h_j / λ_ij) with the weights
    λ_ij = W_ij h_kj / (W h_k)_i, which sum to 1 over j. So, by Jensen,
        -log (Wh)_i <= -Σ_j λ_ij log((W h_k)_i h_j / h_kj),
    with equality at h = h_k. Replacing -log (Wh)_i in f by this bound gives
        g(h | h_k) = C + Σ_j [ s_j h_j - a_j log h_j ],
    with s_j = Σ_i W_ij, a_j = Σ_i v_i λ_ij and
        C = Σ_i (v_i log v_i - v_i) - Σ_i,j v_i λ_ij log((W h_k)_i / h_kj).
    g >= f everywhere on h > 0, g(h_k | h_k) = f(h_k), and g is separable: its
    minimizer is h_j = a_j / s_j, which is kl_mm_step(h_k)."""
    wh_k = KL_W @ h_k
    lam = KL_W * h_k / wh_k[:, None]  # λ_ij, shape (m, 2)
    s = KL_W.sum(axis=0)
    a = KL_V @ lam
    with np.errstate(divide="ignore", invalid="ignore"):
        v_log_v = np.where(KL_V > 0, KL_V * np.log(KL_V), 0.0)
    c = (v_log_v - KL_V).sum() - (KL_V[:, None] * lam * np.log(wh_k[:, None] / h_k)).sum()
    h1, h2 = h
    # log 0 = -inf: g = +inf on the axes, where a_j > 0.
    with np.errstate(divide="ignore"):
        return c + s[0] * h1 - a[0] * np.log(h1) + s[1] * h2 - a[1] * np.log(h2)


def _kl_minimizer(tol=1e-15, max_iter=100_000):
    # The constrained minimizer, computed once by iterating MM until it no
    # longer moves (relative change below tol). MM keeps h > 0: a component
    # whose minimizer is 0 only tends to 0, linearly (here by 0.82 per step).
    # Such a component, below 1e-12 · max(h), is set to 0; one more MM step
    # then solves the remaining problem in h_1 exactly (h_1 = Σv / Σ_i W_i1).
    h = np.array([1.0, 1.0])
    for _ in range(max_iter):
        h_next = kl_mm_step(h)
        if np.abs(h_next - h).max() <= tol * np.abs(h).max():
            break
        h = h_next
    h = np.where(h_next < 1e-12 * h_next.max(), 0.0, h_next)
    return kl_mm_step(h)


KL = Problem(
    name="kl",
    f=kl_f,
    grad=kl_grad,
    hess=kl_hess,
    # In h >= 0, away from the singularity at h = 0 (f = +inf there): the
    # minimizer is on the bottom edge h_2 = 0.
    xlim=(0.2, 3.2),
    ylim=(0.0, 3.0),
    project=Orthant(),
    x_star_constrained=_kl_minimizer(),
    axis_labels=("$h_1$", "$h_2$"),
)


PROBLEMS = {problem.name: problem for problem in (QUADRATIC, ROSENBROCK, KL)}

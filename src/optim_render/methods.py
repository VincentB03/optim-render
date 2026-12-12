"""Optimization methods. Each returns the array of iterates x_0, ..., x_n."""

from collections.abc import Callable
from typing import TypeAlias

import numpy as np

# Functions of a point x, an array of shape (2,).
Objective: TypeAlias = Callable[[np.ndarray], float]
Gradient: TypeAlias = Callable[[np.ndarray], np.ndarray]  # shape (2,)
Hessian: TypeAlias = Callable[[np.ndarray], np.ndarray]  # shape (2, 2)
PointMap: TypeAlias = Callable[[np.ndarray], np.ndarray]  # a projection, an MM step


# --- First-order methods ----------------------------------------------------


def gradient_descent(grad: Gradient, x0: np.ndarray, step: float, n_iter: int) -> np.ndarray:
    xs = [x0]
    for _ in range(n_iter):
        x_new = xs[-1] - step * grad(xs[-1])
        xs.append(x_new)
    return np.array(xs)


def momentum(grad: Gradient, x0: np.ndarray, step: float, beta: float, n_iter: int) -> np.ndarray:
    # Heavy ball: x_{k+1} = x_k - step * grad(x_k) + beta * (x_k - x_{k-1}),
    # with x_{-1} = x_0 (no initial velocity).
    xs = [x0]
    x_prev = x0
    for _ in range(n_iter):
        x = xs[-1]
        x_new = x - step * grad(x) + beta * (x - x_prev)
        x_prev = x
        xs.append(x_new)
    return np.array(xs)


def nesterov(grad: Gradient, x0: np.ndarray, step: float, beta: float, n_iter: int) -> np.ndarray:
    # Like heavy ball, but the gradient is taken at the extrapolated point:
    # y_k = x_k + beta * (x_k - x_{k-1}),  x_{k+1} = y_k - step * grad(y_k).
    xs = [x0]
    x_prev = x0
    for _ in range(n_iter):
        x = xs[-1]
        y = x + beta * (x - x_prev)
        x_new = y - step * grad(y)
        x_prev = x
        xs.append(x_new)
    return np.array(xs)


def adam(
    grad: Gradient,
    x0: np.ndarray,
    step: float,
    n_iter: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> np.ndarray:
    # m: moving average of the gradient, v: moving average of its square.
    # The step is divided by sqrt(v), coordinate by coordinate.
    xs = [x0]
    m = np.zeros_like(x0, dtype=float)
    v = np.zeros_like(x0, dtype=float)
    for k in range(1, n_iter + 1):
        g = grad(xs[-1])
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**k)  # bias correction: m and v start at 0
        v_hat = v / (1 - beta2**k)
        x_new = xs[-1] - step * m_hat / (np.sqrt(v_hat) + eps)
        xs.append(x_new)
    return np.array(xs)


# --- Newton and MM ----------------------------------------------------------


def newton(
    grad: Gradient, hess: Hessian, x0: np.ndarray, n_iter: int, step: float = 1.0
) -> np.ndarray:
    # x_{k+1} = x_k - step * H(x_k)^{-1} grad(x_k). We solve the linear
    # system instead of inverting the Hessian.
    xs = [x0]
    for _ in range(n_iter):
        x = xs[-1]
        x_new = x - step * np.linalg.solve(hess(x), grad(x))
        xs.append(x_new)
    return np.array(xs)


def newton_backtracking(
    f: Objective,
    grad: Gradient,
    hess: Hessian,
    x0: np.ndarray,
    n_iter: int,
    c: float = 1e-4,
    shrink: float = 0.5,
    max_halvings: int = 60,
) -> np.ndarray:
    # Damped Newton. Direction d = -H(x_k)^{-1} grad(x_k); step t = 1, shrink,
    # shrink², ... until the Armijo condition f(x_k + t d) <= f(x_k) + c t grad·d
    # holds. Away from the minimum, H may not be positive definite and d then
    # not a descent direction (grad·d >= 0): d = -grad instead. If no step passes
    # (rounding, at the minimum), x stays: f never increases.
    xs = [x0]
    for _ in range(n_iter):
        x = xs[-1]
        g = grad(x)
        d = -np.linalg.solve(hess(x), g)
        if g @ d >= 0:
            d = -g
        f_x, slope = f(x), g @ d
        t = 1.0
        for _ in range(max_halvings):
            if f(x + t * d) <= f_x + c * t * slope:
                break
            t *= shrink
        else:
            t = 0.0
        xs.append(x + t * d)
    return np.array(xs)


def mm(argmin_majorant: PointMap, x0: np.ndarray, n_iter: int) -> np.ndarray:
    # Majorization-minimization: at each step, minimize a function g(. | x_k)
    # that lies above f everywhere and touches it at x_k. Then f(x_{k+1}) <= f(x_k).
    xs = [x0]
    for _ in range(n_iter):
        xs.append(argmin_majorant(xs[-1]))
    return np.array(xs)


# --- Projected gradient -----------------------------------------------------


def projected_gradient(
    grad: Gradient, project: PointMap, x0: np.ndarray, step: float, n_iter: int
) -> np.ndarray:
    # A gradient step, then back into the feasible set.
    xs = [project(x0)]
    for _ in range(n_iter):
        x_new = project(xs[-1] - step * grad(xs[-1]))
        xs.append(x_new)
    return np.array(xs)


def projected_gradient_backtracking(
    f: Objective,
    grad: Gradient,
    project: PointMap,
    x0: np.ndarray,
    n_iter: int,
    step0: float = 1.0,
    c: float = 1e-4,
    shrink: float = 0.5,
    max_halvings: int = 60,
    return_steps: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # Projected gradient with Armijo backtracking along the projection arc:
    # x(t) = P(x_k - t grad(x_k)), with t = step0, step0 * shrink, ... until
    # f(x(t)) <= f(x_k) + c grad(x_k)·(x(t) - x_k). If no step passes
    # (rounding, at the minimum), x stays. return_steps: also return the
    # step taken at each iteration (to draw the projection segments).
    xs, steps = [project(x0)], []
    for _ in range(n_iter):
        x = xs[-1]
        g, f_x = grad(x), f(x)
        t = step0
        for _ in range(max_halvings):
            x_new = project(x - t * g)
            if f(x_new) <= f_x + c * g @ (x_new - x):
                break
            t *= shrink
        else:
            t, x_new = 0.0, x
        xs.append(x_new)
        steps.append(t)
    if return_steps:
        return np.array(xs), np.array(steps)
    return np.array(xs)

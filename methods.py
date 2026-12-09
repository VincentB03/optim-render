"""Optimization methods. Each returns the array of iterates x_0, ..., x_n."""

import numpy as np


# --- First-order methods ----------------------------------------------------


def gradient_descent(grad, x0, step, n_iter):
    xs = [x0]
    for _ in range(n_iter):
        x_new = xs[-1] - step * grad(xs[-1])
        xs.append(x_new)
    return np.array(xs)


def momentum(grad, x0, step, beta, n_iter):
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


def nesterov(grad, x0, step, beta, n_iter):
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


def adam(grad, x0, step, n_iter, beta1=0.9, beta2=0.999, eps=1e-8):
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


def newton(grad, hess, x0, n_iter, step=1.0):
    # x_{k+1} = x_k - step * H(x_k)^{-1} grad(x_k). We solve the linear
    # system instead of inverting the Hessian.
    xs = [x0]
    for _ in range(n_iter):
        x = xs[-1]
        x_new = x - step * np.linalg.solve(hess(x), grad(x))
        xs.append(x_new)
    return np.array(xs)


def newton_backtracking(f, grad, hess, x0, n_iter, c=1e-4, shrink=0.5, max_halvings=60):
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


def mm(argmin_majorant, x0, n_iter):
    # Majorization-minimization: at each step, minimize a function g(. | x_k)
    # that lies above f everywhere and touches it at x_k. Then f(x_{k+1}) <= f(x_k).
    xs = [x0]
    for _ in range(n_iter):
        xs.append(argmin_majorant(xs[-1]))
    return np.array(xs)


# --- Projected gradient -----------------------------------------------------


def projected_gradient(grad, project, x0, step, n_iter):
    # A gradient step, then back into the feasible set.
    xs = [project(x0)]
    for _ in range(n_iter):
        x_new = project(xs[-1] - step * grad(xs[-1]))
        xs.append(x_new)
    return np.array(xs)

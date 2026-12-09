"""The test problem: f, its derivatives, and the constraint for projected gradient."""

import numpy as np


def f(p):
    x, y = p
    return x**2 + 10 * y**2


def grad_f(p):
    x, y = p
    return np.array([2 * x, 20 * y])


def hess_f(p):
    return np.array([[2.0, 0.0], [0.0, 20.0]])


# Lipschitz constant of grad_f: the largest eigenvalue of the Hessian.
L = 20.0

# Constraint for projected gradient: the half-plane x + y >= 1, written A·p >= B.
A = np.array([1.0, 1.0])
B = 1.0


def argmin_majorant_lipschitz(x_k):
    # Quadratic majorizer from the Lipschitz constant L:
    # g(x | x_k) = f(x_k) + grad_f(x_k)·(x - x_k) + L/2 * ||x - x_k||^2.
    # Its minimizer is found by setting its gradient to zero.
    return x_k - grad_f(x_k) / L


def project_halfplane(p):
    # Orthogonal projection onto {p : A·p >= B}. If p violates the constraint,
    # move it back onto the line A·p = B along the normal A.
    gap = B - A @ p
    if gap <= 0:
        return p
    return p + gap / (A @ A) * A

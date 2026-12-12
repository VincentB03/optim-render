"""Shared test tools: problem parameters, sample points, finite differences."""

import numpy as np
import pytest

from optim_render.problems import PROBLEMS


def problem_params(problems=None):
    # One pytest parameter per problem, named after it.
    problems = PROBLEMS.values() if problems is None else problems
    return [pytest.param(p, id=p.name) for p in problems]


# Problems with a Lipschitz constant, and with an unconstrained minimizer.
WITH_L = [p for p in PROBLEMS.values() if p.L is not None]
UNCONSTRAINED = [p for p in PROBLEMS.values() if p.x_star is not None]


def sample_points(problem, n=8, seed=0):
    # n points drawn uniformly in the plotting box.
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.uniform(*problem.xlim, n), rng.uniform(*problem.ylim, n)])


def numerical_grad(f, p, h=1e-5):
    # Central differences: (f(p + h e_i) - f(p - h e_i)) / 2h.
    e = np.eye(2)
    return np.array([(f(p + h * e[i]) - f(p - h * e[i])) / (2 * h) for i in range(2)])


def numerical_hess(grad, p, h=1e-5):
    # Central differences of the gradient, one column per direction.
    e = np.eye(2)
    return np.column_stack([(grad(p + h * e[i]) - grad(p - h * e[i])) / (2 * h) for i in range(2)])

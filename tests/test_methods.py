"""Properties of the methods that hold whatever the starting point."""

import numpy as np
import pytest

from functions import QUADRATIC, lipschitz_mm_step
from helpers import problem_params, sample_points
from methods import mm, newton


@pytest.mark.parametrize("problem", problem_params())
def test_mm_decreases_f_at_every_iteration(problem):
    # Holds when L bounds the Hessian along the path; for Rosenbrock, L is only
    # valid on the plotting box, where the sample points are taken.
    for x0 in sample_points(problem, n=5):
        values = problem.f(mm(lipschitz_mm_step(problem), x0, n_iter=50).T)
        assert np.all(np.diff(values) <= 1e-12)


def test_newton_reaches_the_minimum_of_the_quadratic_in_one_iteration():
    problem = QUADRATIC
    for x0 in sample_points(problem):
        xs = newton(problem.grad, problem.hess, x0, n_iter=1)
        np.testing.assert_allclose(xs[1], problem.x_star, atol=1e-12)

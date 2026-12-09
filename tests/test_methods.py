"""Properties of the methods that hold whatever the starting point."""

import numpy as np
import pytest

from functions import QUADRATIC, ROSENBROCK, lipschitz_mm_step
from helpers import problem_params, sample_points
from methods import mm, newton, newton_backtracking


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


@pytest.mark.parametrize("problem", problem_params())
def test_damped_newton_decreases_f_at_every_iteration(problem):
    # The Armijo condition makes f decrease at every step; at the minimum,
    # where no step passes because of rounding, x stays. Rosenbrock's sample
    # points include points where the Hessian is not positive definite.
    for x0 in sample_points(problem, n=20):
        xs = newton_backtracking(problem.f, problem.grad, problem.hess, x0, n_iter=60)
        values = problem.f(xs.T)
        assert np.all(np.diff(values) <= 0)
        moving = values[:-1] - problem.f_star > 1e-12  # strictly, until converged
        assert np.all(np.diff(values)[moving] < 0)


def test_damped_newton_reaches_the_minimum_of_rosenbrock_from_sample_points():
    problem = ROSENBROCK
    for x0 in sample_points(problem, n=20):
        xs = newton_backtracking(problem.f, problem.grad, problem.hess, x0, n_iter=100)
        np.testing.assert_allclose(xs[-1], problem.x_star, atol=1e-8)

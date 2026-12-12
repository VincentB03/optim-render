"""Properties of the methods that hold whatever the starting point."""

import numpy as np
import pytest
from helpers import UNCONSTRAINED, WITH_L, problem_params, sample_points

from optim_render.methods import mm, newton, newton_backtracking, projected_gradient_backtracking
from optim_render.problems import KL, QUADRATIC, ROSENBROCK, kl_mm_step, lipschitz_mm_step


@pytest.mark.parametrize("problem", problem_params(WITH_L))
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


@pytest.mark.parametrize("problem", problem_params(UNCONSTRAINED))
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


def test_kl_mm_keeps_h_positive_and_decreases_f_at_every_iteration():
    for h0 in sample_points(KL, n=10):
        xs = mm(kl_mm_step, h0, n_iter=300)
        assert np.all(xs > 0)
        # f decreases, up to rounding once converged (f ≈ 9.2: one ulp is 1.8e-15).
        assert np.all(np.diff(KL.f(xs.T)) <= 1e-12)


@pytest.mark.parametrize("step0", [1.0, 0.25])
def test_kl_projected_gradient_backtracking_stays_feasible_and_decreases_f(step0):
    for h0 in sample_points(KL, n=10):
        xs, steps = projected_gradient_backtracking(
            KL.f, KL.grad, KL.project, h0, n_iter=200, step0=step0, return_steps=True
        )
        assert np.all(xs >= 0)
        assert np.all(np.diff(KL.f(xs.T)) <= 1e-12)  # up to rounding, as for MM
        assert np.all((0 <= steps) & (steps <= step0))
        np.testing.assert_allclose(xs[-1], KL.x_star_constrained, atol=1e-6)

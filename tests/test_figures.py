"""The lessons the figures state (docstrings of figures.py, README), checked on
the trajectories the figures draw."""

import numpy as np

from figures import N_ITER, STEP, X0
from functions import QUADRATIC, lipschitz_mm_step
from methods import gradient_descent, mm, momentum, nesterov, projected_gradient


def gap(problem, xs, f_star=None):
    f_star = problem.f_star if f_star is None else f_star
    return problem.f(xs.T) - f_star


def first_below(values, threshold):
    # First k with values[k] < threshold.
    return int(np.argmax(values < threshold))


def test_first_order_momentum_and_nesterov_are_faster_but_not_monotone():
    problem = QUADRATIC
    gd = gap(problem, gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER))
    heavy_ball = gap(problem, momentum(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER))
    nest = gap(problem, nesterov(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER))
    # "Much sooner": at most 60 % of the iterations of GD to get below 1e-2
    # (79 for GD, 40 for momentum, 25 for Nesterov).
    assert first_below(heavy_ball, 1e-2) <= 0.6 * first_below(gd, 1e-2)
    assert first_below(nest, 1e-2) <= 0.6 * first_below(gd, 1e-2)
    assert np.all(np.diff(gd) < 0)
    assert np.any(np.diff(heavy_ball) > 0)
    assert np.any(np.diff(nest) > 0)


def test_newton_mm_mm_with_the_lipschitz_majorizer_is_gd_with_step_one_over_l():
    problem = QUADRATIC
    xs_mm = mm(lipschitz_mm_step(problem), X0, n_iter=N_ITER)
    xs_gd = gradient_descent(problem.grad, X0, step=1 / problem.L, n_iter=N_ITER)
    np.testing.assert_allclose(xs_mm, xs_gd, rtol=0, atol=1e-14)


def test_projected_follows_gd_then_slides_along_the_boundary():
    problem = QUADRATIC
    xs_gd = gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER)
    xs = projected_gradient(problem.grad, problem.project, X0, step=STEP, n_iter=N_ITER)
    on_boundary = np.abs(problem.project.value(xs.T)) < 1e-12
    k = int(np.argmax(on_boundary))  # first iterate on the boundary
    assert k > 0
    np.testing.assert_array_equal(xs[:k], xs_gd[:k])  # the same as GD before
    assert np.all(on_boundary[k:])  # on the boundary after
    np.testing.assert_allclose(xs[-1], problem.x_star_constrained, atol=1e-6)

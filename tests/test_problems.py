"""Each Problem: derivatives, minimizers, projection and constraint."""

import numpy as np
import pytest

from functions import PROBLEMS, QUADRATIC, ROSENBROCK, lipschitz_majorant, lipschitz_mm_step
from helpers import numerical_grad, numerical_hess, problem_params, sample_points

CONSTRAINED = [p for p in PROBLEMS.values() if p.project is not None]


@pytest.mark.parametrize("problem", problem_params())
def test_grad_matches_finite_differences(problem):
    for p in sample_points(problem):
        np.testing.assert_allclose(
            problem.grad(p), numerical_grad(problem.f, p), rtol=1e-5, atol=1e-4
        )


@pytest.mark.parametrize("problem", problem_params())
def test_hess_matches_finite_differences(problem):
    for p in sample_points(problem):
        np.testing.assert_allclose(
            problem.hess(p), numerical_hess(problem.grad, p), rtol=1e-5, atol=1e-4
        )


@pytest.mark.parametrize("problem", problem_params())
def test_x_star_is_a_stationary_point_with_value_f_star(problem):
    np.testing.assert_allclose(problem.grad(problem.x_star), 0.0, atol=1e-10)
    assert problem.f(problem.x_star) == pytest.approx(problem.f_star, abs=1e-12)


@pytest.mark.parametrize("problem", problem_params(CONSTRAINED))
def test_projection_is_feasible_and_idempotent(problem):
    for p in sample_points(problem, n=50):
        q = problem.project(p)
        assert problem.project.value(q) >= -1e-12  # feasible
        np.testing.assert_allclose(problem.project(q), q, atol=1e-12)  # P(P(p)) = P(p)


@pytest.mark.parametrize("problem", problem_params(CONSTRAINED))
def test_x_star_constrained_satisfies_kkt(problem):
    # Constraint c(p) = project.value(p) >= 0. KKT at x*: grad f = λ grad c,
    # λ >= 0, c(x*) >= 0 and λ c(x*) = 0.
    x = problem.x_star_constrained
    c = problem.project.value(x)
    grad_f = problem.grad(x)
    grad_c = numerical_grad(problem.project.value, x)
    lam = grad_f @ grad_c / (grad_c @ grad_c)  # least-squares multiplier

    np.testing.assert_allclose(grad_f, lam * grad_c, atol=1e-8)  # stationarity
    assert lam >= 0  # dual feasibility
    assert c >= -1e-12  # primal feasibility
    assert lam * c == pytest.approx(0.0, abs=1e-10)  # complementary slackness


def test_lipschitz_majorant_touches_f_lies_above_it_and_is_minimized_by_mm_step():
    problem = QUADRATIC
    majorant = lipschitz_majorant(problem)
    step = lipschitz_mm_step(problem)
    X, Y = np.meshgrid(np.linspace(*problem.xlim, 61), np.linspace(*problem.ylim, 61))
    for x_k in sample_points(problem, n=5):
        G = majorant((X, Y), x_k)
        assert majorant(x_k, x_k) == pytest.approx(problem.f(x_k))  # touches at x_k
        assert np.all(G >= problem.f((X, Y)) - 1e-9)  # lies above f
        assert majorant(step(x_k), x_k) <= G.min() + 1e-9  # minimized at the MM step


def test_rosenbrock_l_bounds_the_hessian_on_the_box_and_is_reached_at_its_corners():
    problem = ROSENBROCK
    xs = np.linspace(*problem.xlim, 81)
    ys = np.linspace(*problem.ylim, 81)
    largest = np.array([[np.linalg.eigvalsh(problem.hess((x, y))).max() for x in xs] for y in ys])
    assert largest.max() <= problem.L
    for corner in ((-2.0, -1.0), (2.0, -1.0)):
        assert np.linalg.eigvalsh(problem.hess(corner)).max() == pytest.approx(problem.L, abs=1)

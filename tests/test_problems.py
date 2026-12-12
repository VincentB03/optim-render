"""Each Problem: derivatives, minimizers, projection and constraint."""

from functools import partial

import numpy as np
import pytest
from helpers import UNCONSTRAINED, numerical_grad, numerical_hess, problem_params, sample_points

from optim_render.problems import (
    KL,
    KL_V,
    KL_W,
    PROBLEMS,
    QUADRATIC,
    ROSENBROCK,
    kl_majorant,
    kl_mm_step,
    lipschitz_majorant,
    lipschitz_mm_step,
)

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


@pytest.mark.parametrize("problem", problem_params(UNCONSTRAINED))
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


# --- KL -----------------------------------------------------------------------


def test_kl_f_matches_its_formula_on_points_and_on_a_grid():
    # f(h) = Σ_i [v_i log(v_i / (Wh)_i) - v_i + (Wh)_i], with 0 log 0 = 0
    # (some v_i are 0).
    assert np.any(KL_V == 0)
    X, Y = np.meshgrid(np.linspace(*KL.xlim, 7), np.linspace(*KL.ylim, 5))
    F = KL.f((X, Y))
    assert F.shape == X.shape
    for h in np.column_stack([X.ravel(), Y.ravel()]):
        wh = KL_W @ h
        pos = KL_V > 0
        expected = np.sum(KL_V[pos] * np.log(KL_V[pos] / wh[pos])) - KL_V.sum() + wh.sum()
        assert KL.f(h) == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(
        F.ravel(), [KL.f(h) for h in np.column_stack([X.ravel(), Y.ravel()])]
    )


def test_kl_majorant_touches_f_lies_above_it_and_is_minimized_by_the_mm_update():
    # The box includes the axis h_2 = 0, where g = +inf >= f.
    X, Y = np.meshgrid(np.linspace(*KL.xlim, 121), np.linspace(*KL.ylim, 121))
    F = KL.f((X, Y))
    for h_k in sample_points(KL, n=8):
        G = kl_majorant((X, Y), h_k)
        assert kl_majorant(h_k, h_k) == pytest.approx(KL.f(h_k), rel=1e-12)  # touches at h_k
        assert np.all(G >= F - 1e-9)  # lies above f
        h_next = kl_mm_step(h_k)
        assert kl_majorant(h_next, h_k) <= G.min() + 1e-12  # minimized by the update
        # and exactly: the gradient of g(. | h_k) is 0 at the update.
        np.testing.assert_allclose(
            numerical_grad(partial(kl_majorant, h_k=h_k), h_next), 0.0, atol=1e-6
        )


def test_kl_minimizer_satisfies_the_kkt_conditions_of_the_orthant():
    # ∂f/∂h_j = 0 where h_j > 0, and ∂f/∂h_j >= 0 where h_j = 0.
    h = KL.x_star_constrained
    g = KL.grad(h)
    assert np.all(h >= 0)
    np.testing.assert_allclose(g[h > 0], 0.0, atol=1e-12)
    assert np.all(g[h == 0] >= 0)


def test_kl_constraint_is_active_at_the_minimizer():
    # h_true = (2, 0): the minimizer has h_2 = 0 with ∂f/∂h_2 > 0 (strictly), and
    # then h_1 minimizes f(h_1, 0), which gives h_1 = Σ v_i / Σ_i W_i1.
    h = KL.x_star_constrained
    assert h[1] == 0 and h[0] == pytest.approx(1.80, abs=0.005)
    assert KL.grad(h)[1] == pytest.approx(1.89, abs=0.005)
    assert h[0] == pytest.approx(KL_V.sum() / KL_W[:, 0].sum(), rel=1e-14)


@pytest.mark.parametrize("problem", problem_params([QUADRATIC, ROSENBROCK]))
def test_lipschitz_majorant_level_sets_are_circles_of_radius_sqrt_c_grad_over_l(problem):
    # g(x | x_k) = g_min + L/2 ||x - x_{k+1}||², with g_min = f(x_k) - ||∇f||²/2L.
    # Its level g_min + c (f(x_k) - g_min), drawn by animate(), is the circle
    # around x_{k+1} of radius sqrt(c) ||∇f(x_k)|| / L.
    majorant, step = lipschitz_majorant(problem), lipschitz_mm_step(problem)
    for x_k in sample_points(problem, n=5):
        center = step(x_k)
        g_min = majorant(center, x_k)
        radius_1 = np.linalg.norm(problem.grad(x_k)) / problem.L
        for c in (0.1, 1.0, 1.6):
            for angle in np.linspace(0, 2 * np.pi, 7):
                x = center + np.sqrt(c) * radius_1 * np.array([np.cos(angle), np.sin(angle)])
                level = g_min + c * (problem.f(x_k) - g_min)
                assert majorant(x, x_k) == pytest.approx(level, rel=1e-9)

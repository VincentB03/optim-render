"""The lessons the figures state (docstrings of figures.py, README), checked on
the trajectories the figures draw."""

from pathlib import Path

import numpy as np
import pytest

from optim_render.figures import (
    FIGURES,
    KL_STEP0,
    N_ITER,
    PROJECTED_STEP,
    PROJECTED_X0,
    ROSENBROCK_X0,
    STEP,
    STEP_SIZES,
    X0,
    kl_runs,
    lesson,
    rosenbrock_first_order_runs,
    rosenbrock_mm_runs,
)
from optim_render.methods import (
    adam,
    gradient_descent,
    mm,
    momentum,
    nesterov,
    projected_gradient,
    projected_gradient_backtracking,
)
from optim_render.problems import KL, KL_W, QUADRATIC, ROSENBROCK, lipschitz_mm_step


def gap(problem, xs, f_star=None):
    f_star = problem.f_star if f_star is None else f_star
    return problem.f(xs.T) - f_star


def in_box(problem, xs):
    (x0, x1), (y0, y1) = problem.xlim, problem.ylim
    return (x0 <= xs[:, 0]) & (xs[:, 0] <= x1) & (y0 <= xs[:, 1]) & (xs[:, 1] <= y1)


def first_below(values, threshold):
    # First k with values[k] < threshold.
    return int(np.argmax(values < threshold))


def test_step_size_gd_on_the_quadratic_converges_if_and_only_if_step_below_2_over_l():
    # GD on a quadratic multiplies each eigencoordinate by 1 - η λ_i, so it
    # converges from every x0 iff |1 - η λ_i| < 1 for all i, i.e. η < 2/λ_max = 2/L.
    problem = QUADRATIC
    assert 2 / problem.L == 0.1
    assert problem.L == np.linalg.eigvalsh(problem.hess(X0)).max()
    for step in (*STEP_SIZES, 0.099, 0.101):
        values = gap(problem, gradient_descent(problem.grad, X0, step=step, n_iter=400))
        if step < 2 / problem.L:
            assert values[-1] < 1e-6 * values[0]
        else:
            assert values[-1] > 1e6 * values[0]


def test_step_size_the_larger_convergent_step_converges_faster():
    # Rate per iteration: max_i |1 - η λ_i| = 0.96, 0.9 and 0.82 for η = 0.02,
    # 0.05 and 0.09, even though 0.09 zigzags (1 - 20 η < 0).
    problem = QUADRATIC
    final = [
        gap(problem, gradient_descent(problem.grad, X0, step=step, n_iter=40))[-1]
        for step in STEP_SIZES[:3]
    ]
    assert final[0] > final[1] > final[2]
    xs = gradient_descent(problem.grad, X0, step=0.09, n_iter=40)
    assert np.all(xs[1:, 1] * xs[:-1, 1] < 0)  # y changes sign at every iteration
    assert 1e-6 < final[2] < 2e-6  # "a gap of 1e-6 after 40 iterations"
    # A step multiplies x by 1 - 2η and y by 1 - 20η.
    for step, (rate_x, rate_y) in {
        0.05: (0.9, 0.0),
        0.09: (0.82, -0.8),
        0.11: (0.78, -1.2),
    }.items():
        x1 = gradient_descent(problem.grad, X0, step=step, n_iter=1)[1]
        np.testing.assert_allclose(x1, X0 * (rate_x, rate_y), atol=1e-15)
    # η = 0.05 = 1/L: y is 0 after one step. η = 0.11: out of the box at k = 4.
    assert gradient_descent(problem.grad, X0, step=0.05, n_iter=1)[1, 1] == 0
    xs = gradient_descent(problem.grad, X0, step=0.11, n_iter=40)
    assert int(np.argmax(~in_box(problem, xs))) == 4


def test_first_order_momentum_and_nesterov_are_faster_but_not_monotone():
    problem = QUADRATIC
    gd = gap(problem, gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER))
    heavy_ball = gap(problem, momentum(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER))
    nest = gap(problem, nesterov(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER))
    # "Much sooner": 79 iterations for GD to get below 1e-2, 40 for momentum,
    # 25 for Nesterov.
    assert [first_below(v, 1e-2) for v in (gd, heavy_ball, nest)] == [79, 40, 25]
    # Adam's step is a distance per coordinate: at 0.02, it would not reach
    # the minimum in 100 iterations (it moves by at most about 0.02 a step).
    slow_adam = adam(problem.grad, X0, step=0.02, n_iter=N_ITER)
    assert np.abs(np.diff(slow_adam, axis=0)).max() <= 0.021
    assert np.linalg.norm(slow_adam[-1] - problem.x_star) > 0.8  # ends at (0.84, 0.14)
    assert np.all(np.diff(gd) < 0)
    assert np.any(np.diff(heavy_ball) > 0)
    assert np.any(np.diff(nest) > 0)


def test_rosenbrock_gd_crawls_momentum_nesterov_adam_converge_newton_is_fastest():
    problem = ROSENBROCK
    runs = {label.split(" (")[0]: run for label, run in rosenbrock_first_order_runs().items()}
    xs = {label: getattr(run, "xs", run) for label, run in runs.items()}
    values = {label: gap(problem, x) for label, x in xs.items()}
    # GD: a step slightly above 2 / the largest Hessian eigenvalue at x0, yet
    # stable (f decreases at every iteration), and still far from the minimum.
    assert 2 / np.linalg.eigvalsh(problem.hess(ROSENBROCK_X0)).max() == pytest.approx(
        0.00096, abs=1e-5
    )
    assert np.all(np.diff(values["GD"]) <= 0)
    assert values["GD"][-1] > 1e-2
    assert xs["GD"][-1, 0] > 0  # past the bend of the valley, at x = 0
    # Momentum and Nesterov bounce across the valley (f is not monotone), and
    # get within 1e-8 around k = 2000 (2037 and 1935); Adam later (2640).
    for label in ("Momentum", "Nesterov"):
        assert np.any(np.diff(values[label]) > 0)
        assert 1900 <= first_below(values[label], 1e-8) <= 2100
    assert 2500 <= first_below(values["Adam"], 1e-8) <= 2700
    # Newton: at the minimum (to machine precision) at k = 7, with one
    # iterate, x_2, out of the box.
    assert first_below(values["Newton"], 1e-15) == 7
    assert list(np.flatnonzero(~in_box(problem, xs["Newton"]))) == [2]
    assert xs["Newton"][2, 1] < problem.ylim[0]  # below the box


def test_rosenbrock_mm_barely_moves_while_damped_newton_converges():
    problem = ROSENBROCK
    runs = rosenbrock_mm_runs()
    xs_mm, xs_newton = runs["MM (L = 5327)"].xs, runs["Damped Newton (Armijo)"].xs
    assert problem.L == 5327
    np.testing.assert_allclose(xs_mm[0], ROSENBROCK_X0)
    f_mm = problem.f(xs_mm.T)
    assert f_mm[0] == 12.5
    assert 4 < f_mm[-1] < 4.5  # 4.29 after 3000 iterations
    # Damped Newton: at the minimum at k = 22, inside the box, and the Hessian
    # is positive definite at every iterate (the fallback -grad is not used).
    assert first_below(gap(problem, xs_newton), 1e-15) == 22
    assert np.all(in_box(problem, xs_newton))
    for x in xs_newton:
        assert np.linalg.eigvalsh(problem.hess(x)).min() > 0


def test_newton_mm_mm_with_the_lipschitz_majorizer_is_gd_with_step_one_over_l():
    problem = QUADRATIC
    xs_mm = mm(lipschitz_mm_step(problem), X0, n_iter=N_ITER)
    xs_gd = gradient_descent(problem.grad, X0, step=1 / problem.L, n_iter=N_ITER)
    np.testing.assert_allclose(xs_mm, xs_gd, rtol=0, atol=1e-14)


def test_projected_first_step_is_projected_back_and_the_minimum_is_reached_quickly():
    problem = QUADRATIC
    x0, step = PROJECTED_X0, PROJECTED_STEP
    xs_gd = gradient_descent(problem.grad, x0, step=step, n_iter=N_ITER)
    xs = projected_gradient(problem.grad, problem.project, x0, step=step, n_iter=N_ITER)
    assert problem.project.value(x0) > 0  # a feasible start, shared by both runs
    np.testing.assert_array_equal(xs[0], x0)
    # The first step is GD's first step, which lands far outside the set,
    # projected back onto the boundary: a projection segment longer than 2.
    z0 = xs_gd[1]
    assert problem.project.value(z0) < 0
    np.testing.assert_allclose(xs[1], problem.project(z0))
    assert abs(problem.project.value(xs[1])) < 1e-12
    assert np.linalg.norm(xs[1] - z0) > 2
    # x_2 is inside the set, x_3, x_4, ... on the boundary.
    assert problem.project.value(xs[2]) > 0.1
    assert np.all(np.abs(problem.project.value(xs[3:].T)) < 1e-12)
    # The constrained minimum is a fixed point: its gradient step leaves the
    # set, and the projection brings it back to the same point.
    x_star = problem.x_star_constrained
    z_star = x_star - step * problem.grad(x_star)
    assert problem.project.value(z_star) < 0
    np.testing.assert_allclose(problem.project(z_star), x_star, atol=1e-15)
    # The constrained minimum is reached in a few iterations...
    values = gap(problem, xs, problem.f_star_constrained)
    assert first_below(values, 1e-12) <= 10
    np.testing.assert_allclose(xs[-1], problem.x_star_constrained, atol=1e-12)
    # ...while GD zigzags (y changes sign at every iteration) toward the
    # unconstrained minimum.
    assert np.all(xs_gd[1:, 1] * xs_gd[:-1, 1] < 0)
    np.testing.assert_allclose(xs_gd[-1], problem.x_star, atol=1e-6)


def test_kl_mm_stays_positive_while_projected_gradient_reaches_the_boundary_faster():
    problem = KL
    runs = kl_runs()
    mm_run = runs["MM (multiplicative update)"]
    pg_run = runs[f"Projected gradient with backtracking (Armijo, t₀ = {KL_STEP0})"]
    f_star = problem.f_star_constrained
    mm_gap, pg_gap = gap(problem, mm_run.xs, f_star), gap(problem, pg_run.xs, f_star)
    # MM: h > 0 at every iteration, f decreases. h_2 tends to 0 by a constant
    # factor, 1 - (∂f/∂h_2)(h*) / Σ_i W_i2 = 0.82: about 3e-13 at k = 150.
    assert np.all(mm_run.xs > 0)
    assert np.all(np.diff(problem.f(mm_run.xs.T)) <= 1e-12)
    rate = 1 - problem.grad(problem.x_star_constrained)[1] / KL_W[:, 1].sum()
    assert rate == pytest.approx(0.82, abs=0.005)
    h2 = mm_run.xs[:, 1]
    np.testing.assert_allclose(h2[-20:][1:] / h2[-20:][:-1], rate, rtol=1e-3)
    assert 1e-13 < h2[-1] < 1e-12
    # Projected gradient: on h_2 = 0 exactly from k = 5 on.
    on_axis = pg_run.xs[:, 1] == 0
    assert int(np.argmax(on_axis)) == 5 and np.all(on_axis[5:])
    # The first step of the backtracking is accepted almost always (until
    # convergence, where rounding takes over).
    moving = pg_gap[:-1] > 1e-12
    assert np.mean(pg_run.projection_step[moving] == KL_STEP0) > 0.9
    # With an initial step of 1, the gradient steps land up to 1.9 below the
    # axis: at the minimizer, the step 1 is accepted, and h_2 - ∂f/∂h_2 = -1.89.
    xs, steps = projected_gradient_backtracking(
        problem.f, problem.grad, problem.project, mm_run.xs[0], n_iter=150, return_steps=True
    )
    starts = np.array([x - t * problem.grad(x) for x, t in zip(xs[:-1], steps, strict=True)])
    assert starts[:, 1].min() == pytest.approx(-1.89, abs=0.01)
    # About three times faster: 25 against 77 iterations to 1e-6, 52 against
    # 147 to 1e-12.
    assert (first_below(pg_gap, 1e-6), first_below(mm_gap, 1e-6)) == (25, 77)
    for threshold in (1e-6, 1e-12):
        ratio = first_below(mm_gap, threshold) / first_below(pg_gap, threshold)
        assert 2.5 <= ratio <= 3.5


def test_readme_steps_by_hand():
    # The first iterates the README computes by hand or lists in a table.
    problem = QUADRATIC
    grad = problem.grad

    def close(actual, expected, atol=0.005):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)

    # Lesson 1: gradient, one step, and the best step 1/11, of factor 9/11.
    close(grad(X0), (5, 30), 1e-12)
    close(gradient_descent(grad, X0, step=0.05, n_iter=1)[1], (2.25, 0), 1e-12)
    etas = np.linspace(0.001, 0.1, 100_000)
    factors = np.maximum(abs(1 - 2 * etas), abs(1 - 20 * etas))
    assert etas[factors.argmin()] == pytest.approx(1 / 11, abs=1e-5)
    assert factors.min() == pytest.approx(9 / 11, abs=1e-4)
    # Lesson 2: the table of the first three steps, and Adam's first step.
    close(
        gradient_descent(grad, X0, step=STEP, n_iter=3)[1:],
        [(2.40, 0.90), (2.30, 0.54), (2.21, 0.32)],
    )
    close(
        momentum(grad, X0, step=STEP, beta=0.9, n_iter=3)[1:],
        [(2.40, 0.90), (2.21, 0), (1.96, -0.81)],
    )
    close(
        nesterov(grad, X0, step=STEP, beta=0.9, n_iter=3)[1:],
        [(2.40, 0.90), (2.22, 0.22), (1.97, -0.24)],
    )
    close(adam(grad, X0, step=0.1, n_iter=1)[1], (2.4, 1.4), 1e-6)
    # Lesson 5: the gradient step, its projection, the gradient at the
    # constrained minimum, and the projection of the unconstrained one.
    close(grad(PROJECTED_X0), (-1, 50), 1e-12)
    z = PROJECTED_X0 - PROJECTED_STEP * grad(PROJECTED_X0)
    close(z, (-0.41, -2), 1e-12)
    close(problem.project(z), (1.295, -0.295), 1e-12)
    close(grad(problem.x_star_constrained), (20 / 11, 20 / 11), 1e-12)
    assert problem.f_star_constrained == pytest.approx(10 / 11)
    close(problem.project(problem.x_star), (0.5, 0.5), 1e-12)
    assert problem.f(np.array([0.5, 0.5])) == 2.75
    # Lesson 6: the first multiplicative factors.
    h0, h1 = kl_runs()["MM (multiplicative update)"].xs[:2]
    close(h1 / h0, (1.02, 0.63))
    close(h1[1], 1.56)


def test_readme_rosenbrock_curvatures_and_newton_steps():
    problem = ROSENBROCK
    low, high = np.linalg.eigvalsh(problem.hess(problem.x_star))
    assert low == pytest.approx(0.4, abs=0.001) and high == pytest.approx(1000, abs=2)
    assert high / low == pytest.approx(2500, abs=10)
    # Newton's second step takes f from 6 to about 750.
    xs = rosenbrock_first_order_runs()["Newton (η = 1)"]
    np.testing.assert_allclose(problem.f(xs[1:3].T), (6, 750), atol=2)
    # Damped Newton: the same first step, the second one cut to 1/8, full
    # steps at the end, and f decreases until the minimum.
    damped = rosenbrock_mm_runs()["Damped Newton (Armijo)"].xs
    np.testing.assert_allclose(damped[1], xs[1])
    np.testing.assert_allclose(damped[2] - damped[1], (xs[2] - xs[1]) / 8)
    for x, x_next in zip(damped[19:21], damped[20:22], strict=True):
        np.testing.assert_allclose(x_next, x - np.linalg.solve(problem.hess(x), problem.grad(x)))
    assert np.all(np.diff(problem.f(damped[:23].T)) < 0)
    assert 2 / problem.L == pytest.approx(0.0004, abs=3e-5)


def test_readme_states_the_lesson_of_each_figure_under_its_gif():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    gifs = [i for i, line in enumerate(lines) if line.startswith("![") and line.endswith(".gif)")]
    assert len(gifs) == len(FIGURES)
    # In the order of FIGURES, each GIF followed by a blank line and its lesson.
    for i, figure in zip(gifs, FIGURES.values(), strict=True):
        assert lines[i + 1] == ""
        assert lines[i + 2] == "> **Takeaway.** " + lesson(figure)

"""The figures of the README, one function per figure.

    python src/figures.py               # every figure
    python src/figures.py projected     # only fig_projected (names: see FIGURES)

Each figure is written as images/<file>.png and images/<file>.gif, wherever the
command is run from.
"""

import sys
from pathlib import Path

import numpy as np

from functions import (
    KL,
    QUADRATIC,
    ROSENBROCK,
    kl_majorant,
    kl_mm_step,
    lipschitz_majorant,
    lipschitz_mm_step,
)
from methods import (
    adam,
    gradient_descent,
    momentum,
    mm,
    nesterov,
    newton,
    newton_backtracking,
    projected_gradient,
    projected_gradient_backtracking,
)
from plot import Run, render

IMAGES = Path(__file__).resolve().parent.parent / "images"

# Shared by the figures on the quadratic.
X0 = np.array([2.5, 1.5])
N_ITER = 100
STEP = 0.02
QUADRATIC_TITLE = rf"$f(x, y) = x^2 + 10y^2$,   $\eta = {STEP}$"


# Steps of the step-size figure, around the convergence bound 2/L = 0.1.
STEP_SIZES = (0.02, 0.05, 0.09, 0.11)


def fig_step_size():
    """Gradient descent converges if and only if η < 2/L = 0.1: below that bound, the
    larger step converges faster here even though it zigzags, and just above it the
    iterates diverge."""
    problem = QUADRATIC
    render(
        problem,
        IMAGES / "step_size",
        {
            # Four runs of the same method: one sequential palette of GD's
            # color, light for the smallest step, dark for the largest.
            f"GD (η = {step})": Run(
                gradient_descent(problem.grad, X0, step=step, n_iter=40),
                shade=i / (len(STEP_SIZES) - 1),
            )
            for i, step in enumerate(STEP_SIZES)
        },
        title=r"$f(x, y) = x^2 + 10y^2$,   gradient descent converges if $\eta < 2/L = 0.1$",
    )


def fig_first_order():
    """With the same step, momentum and Nesterov get close to the minimum much sooner than
    gradient descent, but f no longer decreases at every iteration."""
    problem = QUADRATIC
    # All methods use the title's step, except where it would not mean the same
    # thing; those give their step in their label. Adam's step is a distance per
    # coordinate (the gradient is normalized): at 0.02 it would move at most
    # 2 units in 100 iterations and never reach the minimum.
    render(
        problem,
        IMAGES / "gd",
        {
            "GD": gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER),
            "Momentum": momentum(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER),
            "Nesterov": nesterov(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER),
            "Adam (η = 0.1)": adam(problem.grad, X0, step=0.1, n_iter=N_ITER),
        },
        title=QUADRATIC_TITLE,
    )


def fig_newton_mm():
    """Newton reaches the minimum of a quadratic in one step, and MM with the Lipschitz
    majorizer is exactly gradient descent with step 1/L."""
    problem = QUADRATIC
    render(
        problem,
        IMAGES / "newton_mm",
        {
            "GD": gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER),
            # With the Lipschitz majorizer, MM is exactly GD with step 1/L: the
            # dashed red line runs over the pink one.
            "GD (η = 1/L)": Run(
                gradient_descent(problem.grad, X0, step=1 / problem.L, n_iter=N_ITER),
                dashed=True,
            ),
            "MM (η = 1/L)": Run(
                mm(lipschitz_mm_step(problem), X0, n_iter=N_ITER),
                majorant=lipschitz_majorant(problem),
            ),
            "Newton (η = 1)": newton(problem.grad, problem.hess, X0, n_iter=N_ITER),
        },
        title=QUADRATIC_TITLE,
    )


# Rosenbrock figures: start on the far side of the valley's bend.
ROSENBROCK_X0 = np.array([-1.5, 2.0])
ROSENBROCK_N_ITER = 3000
ROSENBROCK_STEP = 0.001  # GD, momentum and Nesterov
ROSENBROCK_ADAM_STEP = 0.02
ROSENBROCK_TITLE = r"$f(x, y) = (1 - x)^2 + 100\,(y - x^2)^2$"
# About 150 frames out of 3001 iterations, on a log scale, for a light GIF.
ROSENBROCK_FRAMES = 150


def rosenbrock_first_order_runs():
    """The runs of fig_rosenbrock, by label (also used by the tests)."""
    problem, x0, n_iter, step = ROSENBROCK, ROSENBROCK_X0, ROSENBROCK_N_ITER, ROSENBROCK_STEP
    return {
        # Every run follows the valley: GD is drawn wide and below the others,
        # so that it shows on both sides of the lines that run over it.
        "GD": Run(gradient_descent(problem.grad, x0, step=step, n_iter=n_iter), under=True),
        "Momentum": momentum(problem.grad, x0, step=step, beta=0.9, n_iter=n_iter),
        "Nesterov": nesterov(problem.grad, x0, step=step, beta=0.9, n_iter=n_iter),
        f"Adam (η = {ROSENBROCK_ADAM_STEP})": adam(
            problem.grad, x0, step=ROSENBROCK_ADAM_STEP, n_iter=n_iter
        ),
        "Newton (η = 1)": newton(problem.grad, problem.hess, x0, n_iter=n_iter),
    }


def fig_rosenbrock():
    """In the curved valley of Rosenbrock, gradient descent with a stable step is still far
    from the minimum after 3000 iterations, momentum, Nesterov and Adam get within 1e-8
    of it in 2000 to 2700 iterations, and Newton reaches it in fewer than 10, after one
    step out of the box."""
    # Steps: 0.001 for GD, momentum and Nesterov (slightly above 2 / the
    # largest Hessian eigenvalue at x0, 0.00096, but GD still decreases f at
    # every iteration), 0.02 for Adam (a distance per coordinate), 1 for Newton.
    render(
        ROSENBROCK,
        IMAGES / "rosenbrock",
        rosenbrock_first_order_runs(),
        title=rf"{ROSENBROCK_TITLE},   $\eta = {ROSENBROCK_STEP}$",
        log_frames=ROSENBROCK_FRAMES,
    )


def rosenbrock_mm_runs():
    """The runs of fig_rosenbrock_mm, by label (also used by the tests)."""
    problem, x0, n_iter = ROSENBROCK, ROSENBROCK_X0, ROSENBROCK_N_ITER
    return {
        "MM (L = 5327)": Run(
            mm(lipschitz_mm_step(problem), x0, n_iter=n_iter),
            majorant=lipschitz_majorant(problem),
        ),
        "Damped Newton (Armijo)": Run(
            newton_backtracking(problem.f, problem.grad, problem.hess, x0, n_iter=n_iter)
        ),
    }


def fig_rosenbrock_mm():
    """The Lipschitz majorizer must bound the curvature on the whole box, so with L = 5327
    MM takes gradient steps of 1/5327 and after 3000 iterations has only brought f from
    12.5 to 4.3, while damped Newton reaches the minimum in about 20 iterations."""
    render(
        ROSENBROCK,
        IMAGES / "rosenbrock_mm",
        rosenbrock_mm_runs(),
        title=ROSENBROCK_TITLE,
        log_frames=ROSENBROCK_FRAMES,
    )


# Projected-gradient figure: a step that zigzags, from a feasible point
# whose first gradient step lands far outside the feasible set.
PROJECTED_X0 = np.array([-0.5, 2.5])
PROJECTED_STEP = 0.09


def fig_projected():
    """Projected gradient takes the gradient step, then projects it: its first step lands
    far outside the constraint and is brought back onto the boundary, and it reaches the
    constrained minimum in a few iterations, while gradient descent zigzags toward the
    unconstrained one."""
    problem = QUADRATIC
    x0, step = PROJECTED_X0, PROJECTED_STEP
    # Each method is measured against the minimum of its own problem.
    render(
        problem,
        IMAGES / "projected",
        {
            "GD (unconstrained)": gradient_descent(problem.grad, x0, step=step, n_iter=N_ITER),
            "Projected gradient": Run(
                projected_gradient(problem.grad, problem.project, x0, step=step, n_iter=N_ITER),
                constrained=True,
                projection_step=step,
                under=True,
            ),
        },
        title=rf"$f(x, y) = x^2 + 10y^2$,   $\eta = {step}$",
        show_constraint=True,
    )


# KL figure: both methods from the same strictly positive point.
KL_X0 = np.array([0.5, 2.5])
KL_N_ITER = 150
KL_STEP0 = 0.25


def kl_runs():
    """The runs of fig_kl, by label (also used by the tests)."""
    problem, x0, n_iter = KL, KL_X0, KL_N_ITER
    # Initial step of the backtracking: 0.25. With 1, it converges too, but its
    # gradient steps land up to 1.9 below the box.
    xs, steps = projected_gradient_backtracking(
        problem.f,
        problem.grad,
        problem.project,
        x0,
        n_iter=n_iter,
        step0=KL_STEP0,
        return_steps=True,
    )
    return {
        "MM (multiplicative update)": Run(
            mm(kl_mm_step, x0, n_iter=n_iter), constrained=True, majorant=kl_majorant
        ),
        f"Projected gradient with backtracking (Armijo, t₀ = {KL_STEP0})": Run(
            xs, constrained=True, projection_step=steps
        ),
    }


def fig_kl():
    """The multiplicative MM update keeps h > 0 for free, has no step to tune and decreases
    f at every iteration, but only approaches the active constraint h₂ = 0
    geometrically, while projected gradient with backtracking lands on it exactly after
    5 iterations and converges about three times faster here, at the price of an initial
    step to choose."""
    render(
        KL,
        IMAGES / "kl",
        kl_runs(),
        title=r"$f(h) = D_{\mathrm{KL}}(v \,|\, Wh)$ on $h \geq 0$,   $m = 20$",
        show_constraint=True,
    )


# Figure name (the function name without "fig_") -> function, in README order.
FIGURES = {
    f.__name__.removeprefix("fig_"): f
    for f in (
        fig_step_size,
        fig_first_order,
        fig_newton_mm,
        fig_rosenbrock,
        fig_rosenbrock_mm,
        fig_projected,
        fig_kl,
    )
}


def lesson(figure):
    """The lesson of a figure: its docstring, on one line."""
    return " ".join(figure.__doc__.split())


def main(names):
    if any(name in ("-h", "--help") for name in names):
        print(__doc__)
        for name, f in FIGURES.items():
            print(f"{name}: {lesson(f)}")
        return
    unknown = [name for name in names if name not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure: {', '.join(unknown)}. Figures: {', '.join(FIGURES)}")
    for name in names or FIGURES:
        print(f"{name}: {lesson(FIGURES[name])}")
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])

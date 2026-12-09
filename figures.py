"""The figures of the README, one function per figure.

    python figures.py               # every figure
    python figures.py projected     # only fig_projected (names: see FIGURES)

Each figure is written as <file>.png and <file>.gif in the current directory.
"""

import sys

import numpy as np

from functions import QUADRATIC, lipschitz_majorant, lipschitz_mm_step
from methods import adam, gradient_descent, momentum, mm, nesterov, newton, projected_gradient
from plot import Run, render

# Shared by the figures on the quadratic.
X0 = np.array([2.5, 1.5])
N_ITER = 100
STEP = 0.02
QUADRATIC_TITLE = rf"$f(x, y) = x^2 + 10y^2$,   $\eta = {STEP}$"


# Steps of the step-size figure, around the convergence bound 2/L = 0.1.
STEP_SIZES = (0.02, 0.05, 0.09, 0.11)


def fig_step_size():
    """Gradient descent converges if and only if η < 2/L = 0.1: below that bound, the larger step converges faster here even though it zigzags, and just above it the iterates diverge."""
    problem = QUADRATIC
    render(
        problem,
        "step_size",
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
    """With the same step, momentum and Nesterov get close to the minimum much sooner than gradient descent, but f no longer decreases at every iteration."""
    problem = QUADRATIC
    # All methods use the title's step, except where it would not mean the same
    # thing; those give their step in their label. Adam's step is a distance per
    # coordinate (the gradient is normalized): at 0.02 it would move at most
    # 2 units in 100 iterations and never reach the minimum.
    render(
        problem,
        "gd",
        {
            "GD": gradient_descent(problem.grad, X0, step=STEP, n_iter=N_ITER),
            "Momentum": momentum(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER),
            "Nesterov": nesterov(problem.grad, X0, step=STEP, beta=0.9, n_iter=N_ITER),
            "Adam (η = 0.1)": adam(problem.grad, X0, step=0.1, n_iter=N_ITER),
        },
        title=QUADRATIC_TITLE,
    )


def fig_newton_mm():
    """Newton reaches the minimum of a quadratic in one step, and MM with the Lipschitz majorizer is exactly gradient descent with step 1/L."""
    problem = QUADRATIC
    render(
        problem,
        "newton_mm",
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


# Projected-gradient figure: a step that zigzags, from a feasible point
# whose first gradient step lands far outside the feasible set.
PROJECTED_X0 = np.array([-0.5, 2.5])
PROJECTED_STEP = 0.09


def fig_projected():
    """Projected gradient takes the gradient step, then projects it: its first step lands far outside the constraint and is brought back onto the boundary, and it reaches the constrained minimum in a few iterations, while gradient descent zigzags toward the unconstrained one."""
    problem = QUADRATIC
    x0, step = PROJECTED_X0, PROJECTED_STEP
    # Each method is measured against the minimum of its own problem.
    render(
        problem,
        "projected",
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


# Figure name (the function name without "fig_") -> function, in README order.
FIGURES = {
    f.__name__.removeprefix("fig_"): f
    for f in (fig_step_size, fig_first_order, fig_newton_mm, fig_projected)
}


def main(names):
    if any(name in ("-h", "--help") for name in names):
        print(__doc__)
        for name, f in FIGURES.items():
            print(f"{name}: {f.__doc__}")
        return
    unknown = [name for name in names if name not in FIGURES]
    if unknown:
        sys.exit(f"unknown figure: {', '.join(unknown)}. Figures: {', '.join(FIGURES)}")
    for name in names or FIGURES:
        print(f"{name}: {FIGURES[name].__doc__}")
        FIGURES[name]()


if __name__ == "__main__":
    main(sys.argv[1:])

"""Two-panel figures and GIFs. Run `python plot.py` to produce every figure."""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

from functions import QUADRATIC, lipschitz_mm_step
from methods import adam, gradient_descent, momentum, mm, nesterov, newton, projected_gradient


# One fixed color per method, the same in every figure.
COLORS = {
    "GD": "tab:red",
    "Momentum": "tab:orange",
    "Projected gradient": "tab:green",
    "Nesterov": "tab:purple",
    "Adam": "tab:blue",
    "Newton": "tab:brown",
    "MM": "tab:pink",
}

# Smallest gap drawn on the log axis of the right panel.
GAP_FLOOR = 1e-16


@dataclass
class Run:
    """A trajectory, and how to draw it."""

    xs: np.ndarray
    # Measure f(x_k) - f* against the constrained minimum instead of the unconstrained one.
    constrained: bool = False
    # Dashed line, drawn above the solid ones so that a solid line it coincides
    # with still shows between the dashes.
    dashed: bool = False


def color_of(label):
    # The method name is the part before " (": "GD (unconstrained)" is red like "GD".
    return COLORS[label.split(" (")[0]]


def draw_feasible_set(ax, problem, X, Y):
    # Shade the feasible set {value >= 0} in pale blue, with a sharp boundary.
    V = problem.project.value((X, Y))
    ax.contourf(X, Y, V, levels=[0, np.inf], colors=["#d6e6f7"], zorder=1)
    ax.contour(X, Y, V, levels=[0], colors=["#2f6db5"], linewidths=1.2, zorder=3)


def _figure(problem, trajectories, title, show_constraint):
    # Builds the two-panel figure with empty curves, and returns draw(k),
    # which shows iterations 0..k. plot() calls it once, animate() once per frame.
    runs = {label: r if isinstance(r, Run) else Run(r) for label, r in trajectories.items()}
    fig, (ax_path, ax_gap) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig.suptitle(title)

    # Left panel: level sets of f, on a log scale.
    X, Y = np.meshgrid(np.linspace(*problem.xlim, 300), np.linspace(*problem.ylim, 300))
    Z = problem.f((X, Y)) - problem.f_star
    levels = np.geomspace(Z.max() * 1e-4, Z.max(), 17)
    ax_path.contourf(
        X, Y, Z, levels=levels, norm=LogNorm(), cmap="Greys", alpha=0.08, extend="both", zorder=0
    )
    if show_constraint:
        draw_feasible_set(ax_path, problem, X, Y)
    ax_path.contour(X, Y, Z, levels=levels, colors="0.6", linewidths=0.5, zorder=2)
    x_star = problem.x_star_constrained if show_constraint else problem.x_star
    ax_path.plot(*x_star, "*", color="black", markersize=14, zorder=6)
    ax_path.set_xlim(*problem.xlim)
    ax_path.set_ylim(*problem.ylim)
    ax_path.set_aspect("equal")
    ax_path.set_xlabel("x")
    ax_path.set_ylabel("y")

    # Right panel: f(x_k) - f* against k, on a log scale.
    ax_gap.set_yscale("log")
    ax_gap.grid(alpha=0.3)
    ax_gap.set_xlabel("k")
    ax_gap.set_ylabel(r"$f(x_k) - f^\star$")

    paths, curves, gaps = [], [], []
    for label, run in runs.items():
        color = color_of(label)
        # Dashed lines have long gaps and no markers, so what lies below shows through.
        style = dict(ls=(0, (5, 4)), zorder=5) if run.dashed else dict(ls="-", zorder=4)
        marker = None if run.dashed else "o"
        (path,) = ax_path.plot(
            [], [], marker=marker, color=color, lw=1.5, markersize=2.5, label=label, **style
        )
        ax_path.plot(*run.xs[0], "o", mfc="white", mec="black", markersize=7, zorder=7)
        f_star = problem.f_star_constrained if run.constrained else problem.f_star
        # Floor at machine precision: an exact 0 (Newton) or a tiny negative gap
        # from rounding could not be drawn on a log axis.
        gap = np.maximum(problem.f(run.xs.T) - f_star, GAP_FLOOR)
        (curve,) = ax_gap.plot([], [], color=color, lw=1.5, **style)
        paths.append(path)
        curves.append(curve)
        gaps.append(gap)

    # The curves start empty, so the axis limits are set from the full data.
    n_frames = max(len(run.xs) for run in runs.values())
    all_gaps = np.concatenate(gaps)
    ax_gap.set_xlim(0, n_frames - 1)
    ax_gap.set_ylim(all_gaps.min() / 3, all_gaps.max() * 3)

    for ax in (ax_path, ax_gap):
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=paths, loc="outside lower center", ncol=len(paths), frameon=False)

    def draw(k):
        for path, curve, run, gap in zip(paths, curves, runs.values(), gaps):
            path.set_data(run.xs[: k + 1, 0], run.xs[: k + 1, 1])
            curve.set_data(np.arange(min(k + 1, len(gap))), gap[: k + 1])
        return paths + curves

    return fig, draw, n_frames


def plot(problem, trajectories, filename, title, show_constraint=False):
    fig, draw, n_frames = _figure(problem, trajectories, title, show_constraint)
    draw(n_frames - 1)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def animate(problem, trajectories, filename, title, show_constraint=False, fps=20):
    fig, draw, n_frames = _figure(problem, trajectories, title, show_constraint)
    anim = FuncAnimation(fig, draw, frames=n_frames, interval=1000 / fps, blit=True)
    anim.save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)


def render(problem, name, trajectories, **kwargs):
    plot(problem, trajectories, name + ".png", **kwargs)
    animate(problem, trajectories, name + ".gif", **kwargs)


if __name__ == "__main__":
    problem = QUADRATIC
    x0 = np.array([2.5, 1.5])
    n_iter = 100
    step = 0.02
    title = rf"$f(x, y) = x^2 + 10y^2$,   $\eta = {step}$"
    xs_gd = gradient_descent(problem.grad, x0, step=step, n_iter=n_iter)

    # All methods use the title's step, except where it would not mean the same
    # thing; those give their step in their label. Adam's step is a distance per
    # coordinate (the gradient is normalized): at 0.02 it would move at most
    # 2 units in 100 iterations and never reach the minimum.
    render(
        problem,
        "gd",
        {
            "GD": xs_gd,
            "Momentum": momentum(problem.grad, x0, step=step, beta=0.9, n_iter=n_iter),
            "Nesterov": nesterov(problem.grad, x0, step=step, beta=0.9, n_iter=n_iter),
            "Adam (η = 0.1)": adam(problem.grad, x0, step=0.1, n_iter=n_iter),
        },
        title=title,
    )

    render(
        problem,
        "newton_mm",
        {
            "GD": xs_gd,
            # With the Lipschitz majorizer, MM is exactly GD with step 1/L: the
            # dashed red line runs over the pink one.
            "GD (η = 1/L)": Run(
                gradient_descent(problem.grad, x0, step=1 / problem.L, n_iter=n_iter),
                dashed=True,
            ),
            "MM (η = 1/L)": mm(lipschitz_mm_step(problem), x0, n_iter=n_iter),
            "Newton (η = 1)": newton(problem.grad, problem.hess, x0, n_iter=n_iter),
        },
        title=title,
    )

    # Each method is measured against the minimum of its own problem.
    render(
        problem,
        "projected",
        {
            "GD (unconstrained)": xs_gd,
            "Projected gradient": Run(
                projected_gradient(problem.grad, problem.project, x0, step=step, n_iter=n_iter),
                constrained=True,
            ),
        },
        title=title,
        show_constraint=True,
    )

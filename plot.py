"""Two-panel figures and GIFs. Run `python plot.py` to produce every figure."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

from functions import B, argmin_majorant_lipschitz, f, grad_f, hess_f, project_halfplane
from methods import adam, gradient_descent, momentum, mm, nesterov, newton, projected_gradient


def draw_feasible_set(ax):
    # Shade the feasible set x + y >= 1 in pale blue, with a sharp boundary.
    xline = np.linspace(-3, 3, 2)
    ax.fill_between(xline, B - xline, 3, color="#d6e6f7", lw=0, zorder=1)
    ax.plot(xline, B - xline, color="#2f6db5", lw=1.2, zorder=3)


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


def color_of(label):
    # The method name is the part before " (": "GD (unconstrained)" is red like "GD".
    return COLORS[label.split(" (")[0]]


def _figure(f, trajectories, title, x_star, f_star, decorate):
    # Builds the two-panel figure with empty curves, and returns draw(k),
    # which shows iterations 0..k. plot() calls it once, animate() once per frame.
    # f_star is a number, or a dict {label: f*} when methods solve different problems.
    fig, (ax_path, ax_gap) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig.suptitle(title)

    # Left panel: level sets of f, on a log scale.
    X, Y = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-3, 3, 300))
    Z = f((X, Y))
    levels = np.geomspace(1e-2, Z.max(), 17)
    ax_path.contourf(
        X, Y, Z, levels=levels, norm=LogNorm(), cmap="Greys", alpha=0.08, extend="both", zorder=0
    )
    if decorate is not None:
        decorate(ax_path)
    ax_path.contour(X, Y, Z, levels=levels, colors="0.6", linewidths=0.5, zorder=2)
    ax_path.plot(*x_star, "*", color="black", markersize=14, zorder=6)
    ax_path.set_xlim(-3, 3)
    ax_path.set_ylim(-3, 3)
    ax_path.set_aspect("equal")
    ax_path.set_xlabel("x")
    ax_path.set_ylabel("y")

    # Right panel: f(x_k) - f* against k, on a log scale.
    ax_gap.set_yscale("log")
    ax_gap.grid(alpha=0.3)
    ax_gap.set_xlabel("k")
    ax_gap.set_ylabel(r"$f(x_k) - f^\star$")

    paths, curves, gaps = [], [], []
    for label, xs in trajectories.items():
        color = color_of(label)
        (path,) = ax_path.plot(
            [], [], "o-", color=color, lw=1.5, markersize=2.5, label=label, zorder=4
        )
        ax_path.plot(*xs[0], "o", mfc="white", mec="black", markersize=7, zorder=7)
        fs = f_star[label] if isinstance(f_star, dict) else f_star
        # Floor at machine precision: an exact 0 (Newton) or a tiny negative gap
        # from rounding could not be drawn on a log axis.
        gap = np.maximum(f(xs.T) - fs, GAP_FLOOR)
        (curve,) = ax_gap.plot([], [], color=color, lw=1.5)
        paths.append(path)
        curves.append(curve)
        gaps.append(gap)

    # The curves start empty, so the axis limits are set from the full data.
    n_frames = max(len(xs) for xs in trajectories.values())
    all_gaps = np.concatenate(gaps)
    ax_gap.set_xlim(0, n_frames - 1)
    ax_gap.set_ylim(all_gaps.min() / 3, all_gaps.max() * 3)

    for ax in (ax_path, ax_gap):
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=paths, loc="outside lower center", ncol=len(paths), frameon=False)

    def draw(k):
        for path, curve, xs, gap in zip(paths, curves, trajectories.values(), gaps):
            path.set_data(xs[: k + 1, 0], xs[: k + 1, 1])
            curve.set_data(np.arange(min(k + 1, len(gap))), gap[: k + 1])
        return paths + curves

    return fig, draw, n_frames


def plot(f, trajectories, filename, title, x_star, f_star, decorate=None):
    fig, draw, n_frames = _figure(f, trajectories, title, x_star, f_star, decorate)
    draw(n_frames - 1)
    fig.savefig(filename, dpi=150)
    plt.close(fig)


def animate(f, trajectories, filename, title, x_star, f_star, decorate=None, fps=20):
    fig, draw, n_frames = _figure(f, trajectories, title, x_star, f_star, decorate)
    anim = FuncAnimation(fig, draw, frames=n_frames, interval=1000 / fps, blit=True)
    anim.save(filename, writer=PillowWriter(fps=fps))
    plt.close(fig)


def render(name, trajectories, **kwargs):
    plot(f, trajectories, name + ".png", **kwargs)
    animate(f, trajectories, name + ".gif", **kwargs)


if __name__ == "__main__":
    x0 = np.array([2.5, 1.5])
    n_iter = 100
    step = 0.02
    title = rf"$f(x, y) = x^2 + 10y^2$,   $\eta = {step}$"
    xs_gd = gradient_descent(grad_f, x0, step=step, n_iter=n_iter)

    # Unconstrained minimum, and minimum on x + y >= 1 (from the Lagrange conditions).
    x_star, f_star = np.array([0.0, 0.0]), 0.0
    x_star_c = np.array([10 / 11, 1 / 11])
    f_star_c = f(x_star_c)

    # Methods whose step differs from the title's give it in their label.
    render(
        "gd",
        {
            "GD": xs_gd,
            "Momentum": momentum(grad_f, x0, step=step, beta=0.9, n_iter=n_iter),
            "Nesterov": nesterov(grad_f, x0, step=step, beta=0.9, n_iter=n_iter),
            "Adam (η = 0.1)": adam(grad_f, x0, step=0.1, n_iter=n_iter),
        },
        title=title,
        x_star=x_star,
        f_star=f_star,
    )

    render(
        "newton_mm",
        {
            "GD": xs_gd,
            "MM (η = 1/L)": mm(argmin_majorant_lipschitz, x0, n_iter=n_iter),
            "Newton (η = 1)": newton(grad_f, hess_f, x0, n_iter=n_iter),
        },
        title=title,
        x_star=x_star,
        f_star=f_star,
    )

    # Each method is measured against the minimum of its own problem.
    render(
        "projected",
        {
            "GD (unconstrained)": xs_gd,
            "Projected gradient": projected_gradient(
                grad_f, project_halfplane, x0, step=step, n_iter=n_iter
            ),
        },
        title=title,
        x_star=x_star_c,
        f_star={"GD (unconstrained)": f_star, "Projected gradient": f_star_c},
        decorate=draw_feasible_set,
    )
